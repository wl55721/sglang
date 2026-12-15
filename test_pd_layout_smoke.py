"""NPU 单机 PD 冒烟：--cp-kv-layout zigzag-sharded-padded。

单机分卡 PD 拓扑（不占用四机）：
  - prefill: gpu 0-1, tp=2, attn_cp_size=2, zigzag CP,
             USE_LAYOUT=True 时加 --cp-kv-layout zigzag-sharded-padded
  - decode : gpu 2-3, tp=2（无任何 CP/layout 参数）
  - KV 转移: --disaggregation-transfer-backend mooncake
  - sgl-router (lb, 端口=31000) 做 PD dispatch：同一请求自动发 prefill+decode
    并注入 bootstrap 三件套（decode 必须经 HTTP 收到请求才会配对 KV）
  - mooncake_master + mooncake.http_metadata_server 由脚本自启（单机 loopback）

用法：
  1. 把 QWEN3_32B_WEIGHTS_PATH 改成机器上的实际权重路径
  2. USE_LAYOUT=True 跑一遍（layout）；改为 False 再跑一遍（基线）
     两遍输出的 KV 峰值对比即收缩断言（cp=2 时 layout 应约为一半）
  3. python test_pd_layout_smoke.py

注意：跑第二遍前确认第一遍进程已全部退出（脚本 tearDown 会清理）。
"""

import os
import re
import subprocess
import tempfile
import threading
import time
import unittest
from urllib.parse import urlparse

import openai
import requests

from sglang.test.server_fixtures.disaggregation_fixture import popen_launch_sgl_router
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    popen_launch_pd_server,
    terminate_and_kill_process_tree,
)

# ===== 按机器实际环境修改这里 =====
QWEN3_32B_WEIGHTS_PATH = "/home/weights/Qwen3-32B"
PREFILL_BASE_GPU_ID = "0"  # prefill 起始卡号
PREFILL_TP = "2"           # prefill tp-size，必须能整除 ATTN_CP_SIZE
ATTN_CP_SIZE = "2"         # attn_cp_size（>=2 才有真实 CP 分组）
DECODE_BASE_GPU_ID = "2"   # decode 起始卡号（避开 prefill 的卡）
DECODE_TP = "2"            # decode tp-size

# True = layout 模式（--cp-kv-layout zigzag-sharded-padded）
# False = 基线模式（zigzag CP 但 KV 全量存），用于对比
USE_LAYOUT = True


class TestNpuPdLayoutSmoke(CustomTestCase):
    """NPU 单机 PD smoke for --cp-kv-layout zigzag-sharded-padded.

    [Test Category] Functional
    [Test Target] --cp-kv-layout zigzag-sharded-padded / PD prefill + mooncake
    """

    @classmethod
    def _start_mooncake_services(cls):
        """Start mooncake metadata server + master, then wait for readiness."""
        cls.mooncake_master_port = find_available_port(50051)
        cls.mooncake_metrics_port = find_available_port(9003)
        cls.mooncake_metadata_port = find_available_port(8080)

        cls._mooncake_logs = {}
        cls.metadata_service_process = cls._launch_mooncake_service(
            "metadata",
            [
                "python3",
                "-m",
                "mooncake.http_metadata_server",
                "--port",
                str(cls.mooncake_metadata_port),
            ],
            extra_env={"MC_METADATA_HTTP_ALLOW_INSECURE": "1"},
        )
        cls.master_service_process = cls._launch_mooncake_service(
            "master",
            [
                "mooncake_master",
                "--port",
                str(cls.mooncake_master_port),
                "--metrics_port",
                str(cls.mooncake_metrics_port),
            ],
        )
        cls._wait_for_mooncake_services_ready()

    @classmethod
    def _launch_mooncake_service(cls, name, command, extra_env=None):
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        log = tempfile.NamedTemporaryFile(
            prefix=f"mooncake-{name}-", suffix=".log", delete=False
        )
        cls._mooncake_logs[name] = log.name
        with log:
            return subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )

    @classmethod
    def _mooncake_log_tail(cls, name):
        path = cls._mooncake_logs.get(name)
        if not path or not os.path.exists(path):
            return "(no log)"
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-30:])

    @classmethod
    def _wait_for_mooncake_services_ready(cls, timeout: int = 30):
        deadline = time.time() + timeout
        metadata_url = f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata"
        print(f"Waiting for Mooncake services on {metadata_url} ...")
        while time.time() < deadline:
            for name, proc in (
                ("metadata", cls.metadata_service_process),
                ("master", cls.master_service_process),
            ):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"mooncake {name} exited prematurely (code={proc.returncode}); "
                        f"log tail:\n{cls._mooncake_log_tail(name)}"
                    )
            try:
                requests.get(metadata_url, timeout=2)
                print("Mooncake services are ready")
                return
            except requests.RequestException as e:
                print(f"Metadata server not reachable yet: {e}")
            time.sleep(2)
        raise RuntimeError(
            f"Mooncake services not ready within {timeout}s; "
            f"metadata log tail:\n{cls._mooncake_log_tail('metadata')}"
            f"\nmaster log tail:\n{cls._mooncake_log_tail('master')}"
        )

    @classmethod
    def setUpClass(cls):
        parsed = urlparse(DEFAULT_URL_FOR_TEST)
        cls.base_host = parsed.hostname
        base_port = int(parsed.port)
        cls.lb_port = base_port
        cls.prefill_port = base_port + 100
        cls.decode_port = base_port + 200
        cls.bootstrap_port = base_port + 500
        cls.prefill_url = f"http://{cls.base_host}:{cls.prefill_port}"
        cls.decode_url = f"http://{cls.base_host}:{cls.decode_port}"
        cls.lb_url = f"http://{cls.base_host}:{cls.lb_port}"

        cls.model = QWEN3_32B_WEIGHTS_PATH
        cls.mode = "layout" if USE_LAYOUT else "baseline"
        print(f"\n===== [{cls.mode}] launching single-node PD on {cls.base_host} =====")

        # Mooncake first, then snapshot env so every worker inherits the endpoints.
        cls._start_mooncake_services()
        cls.test_env = dict(os.environ)
        cls.test_env.update(
            {
                "MOONCAKE_MASTER": f"127.0.0.1:{cls.mooncake_master_port}",
                # Force mooncake's Ascend/MemFabric data plane: with the
                # default protocol the TCP transport reads the NPU device KV
                # pool via CPU write() and dies with EFAULT. MOONCAKE_PROTOCOL
                # is ignored when this is set (protocol hardcodes "ascend").
                "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "1",
                # Detailed Ascend Direct Transport logs (connection
                # establishment, HCCL error codes) to diagnose the first
                # batch_transfer_sync_write failure.
                "ASCEND_TRANSPORT_PRINT": "1",
                "MC_MS_AUTO_DISC": "0",
                "MOONCAKE_DEVICE": "",
                "MOONCAKE_TE_META_DATA_SERVER": (
                    f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata"
                ),
                "MOONCAKE_GLOBAL_SEGMENT_SIZE": "4294967296",
            }
        )
        # ASCEND_USE_FIA must only be set on the prefill side: CP attention on
        # Ascend requires the FIA path, while decode keeps its original route.
        cls.prefill_env = dict(cls.test_env)
        cls.prefill_env["ASCEND_USE_FIA"] = "1"

        cls.start_prefill()
        cls.start_decode()
        cls._wait_ready(cls.prefill_url + "/health")
        cls._wait_ready(cls.decode_url + "/health")
        # sgl-router does the PD dispatch: it reads each worker's PD role and
        # bootstrap port from /server_info, then forwards every request to both
        # prefill and decode with the bootstrap triplet injected. Without it a
        # client-side request only reaches prefill and decode never pairs.
        cls.launch_router()
        time.sleep(5)

    @staticmethod
    def _wait_ready(url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH):
        from sglang.utils import wait_for_http_ready

        wait_for_http_ready(url=url, timeout=timeout)
        print(f"Server {url} is ready")

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--base-gpu-id",
            PREFILL_BASE_GPU_ID,
            "--tp-size",
            PREFILL_TP,
            "--attn-cp-size",
            ATTN_CP_SIZE,
            "--enable-prefill-cp",
            "--cp-strategy",
            "zigzag",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(cls.bootstrap_port),
            "--port",
            str(cls.prefill_port),
            "--enable-metrics",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        if USE_LAYOUT:
            prefill_args += [
                "--cp-kv-layout",
                "zigzag-sharded-padded",
                # A sharded layout forbids radix caching/streaming sessions
                # (mem_cache registry gate).
                "--disable-radix-cache",
            ]
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            env=cls.prefill_env,
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(cls.bootstrap_port),
            "--base-gpu-id",
            DECODE_BASE_GPU_ID,
            "--tp-size",
            DECODE_TP,
            "--port",
            str(cls.decode_port),
            "--enable-metrics",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
            env=cls.test_env,
        )

    @classmethod
    def launch_router(cls):
        cls.process_lb = popen_launch_sgl_router(
            cls.model,
            [cls.prefill_url, cls.decode_url],
            host=cls.base_host,
            port=cls.lb_port,
        )

    @classmethod
    def tearDownClass(cls):
        for proc in [
            cls.process_lb,
            cls.process_decode,
            cls.process_prefill,
        ]:
            if proc:
                try:
                    terminate_and_kill_process_tree(proc)
                except Exception as e:
                    print(f"Error killing process {proc.pid}: {e}")
        for proc in [
            getattr(cls, "master_service_process", None),
            getattr(cls, "metadata_service_process", None),
        ]:
            if proc and proc.poll() is None:
                try:
                    terminate_and_kill_process_tree(proc)
                except Exception as e:
                    print(f"Error killing Mooncake service {proc.pid}: {e}")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _long_prompt(target_tokens: int = 8000) -> str:
        """A long synthetic text so the zigzag stripe path actually engages."""
        paragraph = (
            "The logistics company operates a network of regional warehouses "
            "that receive shipments from manufacturers, consolidate orders by "
            "destination, and dispatch trucks along fixed routes every morning. "
            "Inventory is counted twice a day, and discrepancies above two "
            "percent trigger a full audit of the affected aisle. Drivers log "
            "delivery confirmations on handheld devices, which sync to the "
            "central scheduling system within minutes. "
        )
        repeats = max(target_tokens // 70, 10)
        text = paragraph * repeats
        return (
            "把下面这段材料总结成三句话，不要遗漏核心运营流程：\n\n"
            + text
            + "\n\n请开始总结。"
        )

    def _metrics_snapshot(self, url):
        """Pull KV-related gauges from /metrics as {metric_name: value}."""
        snapshot = {}
        try:
            text = requests.get(url, timeout=5).text
        except requests.RequestException:
            return snapshot
        for name in (
            "sglang:token_usage",
            "sglang:full_token_usage",
            "sglang:sum_seq_lens",
            "sglang:decode_sum_seq_lens",
        ):
            for m in re.finditer(
                rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)",
                text,
                re.MULTILINE,
            ):
                snapshot[name] = max(snapshot.get(name, 0.0), float(m.group(1)))
        return snapshot

    def _chat(self, long_prompt):
        """Send one request through the sgl-router (PD dispatch injects the
        bootstrap triplet on both prefill and decode sides)."""
        client = openai.Client(
            api_key="sk-123456",
            base_url=f"{self.lb_url}/v1",
        )
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": long_prompt}],
            temperature=0,
            max_tokens=200,
        )
        text = response.choices[0].message.content
        return text

    # ------------------------------------------------------------------
    # tests
    # ------------------------------------------------------------------

    def test_pd_smoke_and_kv_usage(self):
        long_prompt = self._long_prompt(8000)
        metrics_url = f"{self.prefill_url}/metrics"

        # Background sampler: KV gauges peak during prefill+transfer, and the
        # pool is freed once the request finishes, so poll while it runs.
        stop = threading.Event()
        peak = {}

        def _sample():
            while not stop.is_set():
                for k, v in self._metrics_snapshot(metrics_url).items():
                    peak[k] = max(peak.get(k, 0.0), v)
                time.sleep(0.5)

        sampler = threading.Thread(target=_sample, daemon=True)
        sampler.start()

        try:
            text = self._chat(long_prompt)
        finally:
            time.sleep(2)
            stop.set()
            sampler.join(timeout=5)

        print(f"\n[{self.mode}] response (first 200 chars): {text!r}")
        self.assertIsNotNone(text)
        self.assertGreater(len(text), 0, "PD request returned an empty response")

        print(f"[{self.mode}] KV gauge peaks during request: {peak}")
        # Record the peaks for the baseline-vs-layout comparison; values are
        # printed (not asserted) because pool sizing differs between runs.
        with open(f"kv_peak_{self.mode}.txt", "w") as f:
            f.write(repr(peak))


if __name__ == "__main__":
    unittest.main()

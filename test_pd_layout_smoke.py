"""NPU 单机 PD 冒烟 + layout 前后基准对比：--cp-kv-layout interleave-sharded-padded。

单机分卡 PD 拓扑（不占用四机）：
  - prefill: gpu 0-1, tp=2, attn_cp_size=2, interleave CP,
             layout 轮加 --cp-kv-layout interleave-sharded-padded
  - decode : gpu 2-3, tp=2（无任何 CP/layout 参数）
  - KV 转移: --disaggregation-transfer-backend mooncake
  - sgl-router (lb, 端口=31000) 做 PD dispatch：同一请求自动发 prefill+decode
    并注入 bootstrap 三件套（decode 必须经 HTTP 收到请求才会配对 KV）
  - mooncake_master + mooncake.http_metadata_server 由脚本自启（单机 loopback）

用法：
  1. 把 QWEN3_32B_WEIGHTS_PATH 改成机器上的实际权重路径
  2. python test_pd_layout_smoke.py
     依次自动跑 baseline（KV 全量存）与 layout（interleave-sharded-padded）两轮，
     每轮先跑 GSM8K 精度评测（量化验证 KV 分片读写正确性），再发 5 条长 prompt
     流式请求记录 TTFT/端到端时延/解码速度，全程后台采样 KV 峰值，
     两轮结束后自动打印对比表（cp=2 时 layout 的 KV 峰值应约为 baseline 一半，
     GSM8K 精度两轮应相当——layout 轮精度崩塌即 KV 分片损坏）。
  3. 只跑其中一轮：python test_pd_layout_smoke.py TestNpuPdLayoutSharded
     （或 TestNpuPdLayoutBaseline）；此时跳过对比表。
     只跑时延基准不跑 GSM8K：python test_pd_layout_smoke.py \
         TestNpuPdLayoutSharded.test_pd_smoke_benchmark

GSM8K 环境变量（可选）：SGLANG_GSM8K_NUM_EXAMPLES / _NUM_THREADS /
  _MAX_NEW_TOKENS / _NUM_SHOTS / _DATA_PATH（离线 test.jsonl）/ _MIN_ACCURACY。

注意：两轮会先后完整起停服务器（tearDownClass 已清理），总耗时约为单轮两倍
（GSM8K 评测时间另计，取决于样例数与并发）。
"""

import json
import os
import re
import statistics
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

# 每轮基准压测的请求数与输出长度
BENCH_REQUESTS = 5
BENCH_MAX_TOKENS = 200

# GSM8K 精度评测（test_gsm8k_accuracy）：验证 layout 轮 KV 分片读写的量化正确性。
# 离线环境用 SGLANG_GSM8K_DATA_PATH 指向本地 test.jsonl，否则自动从 GitHub 下载并缓存。
GSM8K_NUM_EXAMPLES = int(os.environ.get("SGLANG_GSM8K_NUM_EXAMPLES", "200"))
GSM8K_NUM_THREADS = int(os.environ.get("SGLANG_GSM8K_NUM_THREADS", "64"))
GSM8K_MAX_NEW_TOKENS = int(os.environ.get("SGLANG_GSM8K_MAX_NEW_TOKENS", "512"))
GSM8K_NUM_SHOTS = int(os.environ.get("SGLANG_GSM8K_NUM_SHOTS", "5"))
GSM8K_DATA_PATH = os.environ.get("SGLANG_GSM8K_DATA_PATH", "") or None
# 精度下限（分片损坏的典型症状是精度崩塌到 ~0；两轮的精确对比看打印的对比表）
GSM8K_MIN_ACCURACY = float(os.environ.get("SGLANG_GSM8K_MIN_ACCURACY", "0.5"))

# 对比用的 KV 相关指标（取运行期峰值；prefill 侧 metrics 上实际存在的 gauge）
KV_GAUGES = (
    "sglang:token_usage",
    "sglang:full_token_usage",
)


def _result_path(mode: str) -> str:
    return f"pd_smoke_result_{mode}.json"


class _NpuPdSmokeBase:
    """服务器生命周期 + 请求/采样实现；由两个 TestCase 子类按 USE_LAYOUT 混入。"""

    # True = layout 模式（--cp-kv-layout interleave-sharded-padded）
    # False = 基线模式（interleave CP 但 KV 全量存），用于对比
    USE_LAYOUT = True

    @classmethod
    def setUpClass(cls):
        cls.mode = "layout" if cls.USE_LAYOUT else "baseline"
        # 清掉上一轮的同名结果文件，避免崩溃后留下旧数据混入对比
        try:
            os.remove(_result_path(cls.mode))
        except OSError:
            pass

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
            "interleave",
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
            # 两轮统一禁用 radix cache 以对齐控制变量：sharded layout 的
            # mem_cache registry gate 本来就要求禁用；若 baseline 轮保留
            # radix cache，gsm8k 的 5-shot 公共前缀只在 baseline 轮可复用
            # （命中只省计算但前缀页照样驻留并锁定），会污染 KV 峰值对比。
            "--disable-radix-cache",
        ]
        if cls.USE_LAYOUT:
            prefill_args += [
                "--cp-kv-layout",
                "interleave-sharded-padded",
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
            getattr(cls, "process_lb", None),
            getattr(cls, "process_decode", None),
            getattr(cls, "process_prefill", None),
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
    def _long_prompt(target_tokens: int = 8000, variant: int = 0) -> str:
        """A long synthetic text so the interleave stripe path actually engages.

        variant 选不同主题段落：5 条请求内容完全不同，用于判别 layout 轮
        的退化输出是"页复用读到上一次请求的 KV 残留"（换内容后恢复）
        还是"传输/分配 offset 错位"（换内容后仍退化）。
        """
        paragraphs = (
            # 0: logistics
            "The logistics company operates a network of regional warehouses "
            "that receive shipments from manufacturers, consolidate orders by "
            "destination, and dispatch trucks along fixed routes every morning. "
            "Inventory is counted twice a day, and discrepancies above two "
            "percent trigger a full audit of the affected aisle. Drivers log "
            "delivery confirmations on handheld devices, which sync to the "
            "central scheduling system within minutes. ",
            # 1: hospital
            "The regional hospital routes patients through a triage desk that "
            "assigns urgency scores before wards are chosen by availability. "
            "Nurses record vitals on tablets every four hours, and abnormal "
            "readings page the duty doctor immediately. Pharmacy orders are "
            "batched twice per shift, and expired stock is quarantined the "
            "same afternoon it is detected by the audit team. ",
            # 2: school
            "The district school centralizes lesson plans in a shared library "
            "where teachers adapt templates to their class level each week. "
            "Attendance is taken electronically at the first bell, and absences "
            "longer than three days trigger a counselor callback. Exams are "
            "printed overnight, graded by scanners, and results reach parents "
            "through the portal before the weekend. ",
            # 3: bank
            "The community bank opens branch counters at nine and routes loan "
            "files to a back office that scores applicants against policy "
            "rules. Tellers reconcile cash drawers twice daily, and gaps above "
            "a fixed threshold freeze the account until a supervisor recounts "
            "it. Card disputes are logged by phone agents and resolved within "
            "ten business days by the investigations desk. ",
            # 4: hotel
            "The seaside hotel assigns rooms by a yield system that balances "
            "advance bookings against walk-in demand every evening. Housekeeping "
            "inspects each vacated room against a checklist before it returns "
            "to the pool, and failed inspections reopen a work order. Restaurant "
            "stock is ordered per forecast, and shortages are flagged to the "
            "chief chef before the dinner service begins. ",
        )
        paragraph = paragraphs[variant % len(paragraphs)]
        repeats = max(target_tokens // 70, 10)
        text = paragraph * repeats
        return (
            "把下面这段材料总结成三句话，不要遗漏核心运营流程：\n\n"
            + text
            + "\n\n请开始总结。"
        )

    @staticmethod
    def _metrics_snapshot(url):
        """Pull KV-related gauges from /metrics as {metric_name: value}."""
        snapshot = {}
        try:
            text = requests.get(url, timeout=5).text
        except requests.RequestException:
            return snapshot
        for name in KV_GAUGES:
            for m in re.finditer(
                rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)",
                text,
                re.MULTILINE,
            ):
                snapshot[name] = max(snapshot.get(name, 0.0), float(m.group(1)))
        return snapshot

    def _chat_stream(self, long_prompt):
        """流式发送一条请求，返回 (text, ttft, e2e, output_chunks)。

        output_chunks 按流式 delta 计数，近似等于输出 token 数。
        """
        client = openai.Client(api_key="sk-123456", base_url=f"{self.lb_url}/v1")
        t0 = time.perf_counter()
        ttft = None
        text_parts = []
        chunks = 0
        stream = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": long_prompt}],
            temperature=0,
            max_tokens=BENCH_MAX_TOKENS,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            content = delta.content if delta else None
            if not content:
                continue
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks += 1
            text_parts.append(content)
        e2e = time.perf_counter() - t0
        return "".join(text_parts), ttft, e2e, chunks

    def _run_with_kv_sampling(self, fn, settle: float = 2.0):
        """Run fn() with a background /metrics sampler; return (fn_result, peak).

        KV gauges peak while requests run (prefill+transfer), and the pool is
        freed once they finish, so poll in the background and stop after a
        settle delay.
        """
        metrics_url = f"{self.prefill_url}/metrics"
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
            return fn(), peak
        finally:
            time.sleep(settle)
            stop.set()
            sampler.join(timeout=5)

    def _merge_result(self, patch: dict):
        """Merge patch into the round's result JSON.

        unittest runs methods alphabetically: test_gsm8k_accuracy writes the
        gsm8k block first, test_pd_smoke_benchmark appends the benchmark block
        afterwards; merging keeps both when the whole class runs.
        """
        path = _result_path(self.mode)
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = {"mode": self.mode}
        data.update(patch)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    # ------------------------------------------------------------------
    # tests
    # ------------------------------------------------------------------

    def test_pd_smoke_benchmark(self):
        def _run():
            samples = []
            for i in range(BENCH_REQUESTS):
                # 每条请求用不同主题的 prompt（长度一致，两轮公平）
                text, ttft, e2e, tokens = self._chat_stream(
                    self._long_prompt(8000, variant=i)
                )
                self.assertIsNotNone(text)
                self.assertGreater(
                    len(text), 0, "PD request returned an empty response"
                )
                samples.append(
                    {"ttft": ttft, "e2e": e2e, "tokens": tokens, "head": text[:80]}
                )
                print(
                    f"[{self.mode}] request {i + 1}/{BENCH_REQUESTS}: "
                    f"ttft={ttft:.3f}s e2e={e2e:.3f}s out_tokens={tokens} "
                    f"decode={tokens / max(e2e - ttft, 1e-6):.1f} tok/s"
                )
            return samples

        samples, peak = self._run_with_kv_sampling(_run)

        def _stats(key):
            xs = [s[key] for s in samples]
            return {
                "min": min(xs),
                "mean": statistics.mean(xs),
                "median": statistics.median(xs),
                "max": max(xs),
            }

        tok_s = [s["tokens"] / max(s["e2e"] - s["ttft"], 1e-6) for s in samples]
        summary = {
            "ttft": _stats("ttft"),
            "e2e": _stats("e2e"),
            "tokens": _stats("tokens"),
            "decode_tok_s": {
                "min": min(tok_s),
                "mean": statistics.mean(tok_s),
                "median": statistics.median(tok_s),
                "max": max(tok_s),
            },
        }

        # 统一打印每条响应开头，便于发现退化重复文本（KV 分片错位的典型症状）
        print(f"\n[{self.mode}] response heads:")
        for i, s in enumerate(samples):
            print(f"  {i + 1}: {s['head']!r}")
        print(f"[{self.mode}] KV gauge peaks during benchmark: {peak}")
        print(f"[{self.mode}] benchmark summary:\n{json.dumps(summary, indent=2)}")

        self._merge_result({"kv_peak": peak, "summary": summary})
        print(f"[{self.mode}] results written to {_result_path(self.mode)}")

    def test_gsm8k_accuracy(self):
        """GSM8K 精度评测：layout 轮 KV 分片读写正确性的量化验收。

        走同一条 sgl-router PD 链路（/v1/completions，与 NPU CI 的
        GSM8KAscendMixin 同款）；KV 分片错位表现为精度崩塌（≈0），
        与 baseline 轮对比即可区分"性能差异"与"正确性退化"。
        """
        from types import SimpleNamespace

        from sglang.test.run_eval import run_eval

        def _run():
            args = SimpleNamespace(
                max_tokens=GSM8K_MAX_NEW_TOKENS,
                base_url=self.lb_url,
                model=self.model,
                eval_name="gsm8k",
                api="completion",
                num_examples=GSM8K_NUM_EXAMPLES,
                num_threads=GSM8K_NUM_THREADS,
                num_shots=GSM8K_NUM_SHOTS,
                gsm8k_data_path=GSM8K_DATA_PATH,
            )
            return run_eval(args)

        metrics, peak = self._run_with_kv_sampling(_run)
        accuracy = metrics["score"]
        print(
            f"\n[{self.mode}] GSM8K accuracy: {accuracy:.3f} "
            f"({GSM8K_NUM_EXAMPLES} examples, {GSM8K_NUM_SHOTS}-shot, "
            f"latency={metrics.get('latency', 0):.1f}s)"
        )
        print(f"[{self.mode}] KV gauge peaks during GSM8K eval: {peak}")

        self._merge_result(
            {
                "gsm8k": {
                    "accuracy": accuracy,
                    "num_examples": GSM8K_NUM_EXAMPLES,
                    "num_shots": GSM8K_NUM_SHOTS,
                    "latency": metrics.get("latency"),
                    "output_throughput": metrics.get("output_throughput"),
                    "kv_peak": peak,
                }
            }
        )
        self.assertGreaterEqual(
            accuracy,
            GSM8K_MIN_ACCURACY,
            f"GSM8K accuracy {accuracy:.3f} < {GSM8K_MIN_ACCURACY} in "
            f"[{self.mode}] round: KV sharded read/write is likely corrupted",
        )


class TestNpuPdLayoutBaseline(_NpuPdSmokeBase, CustomTestCase):
    """baseline：interleave CP，但 KV 全量存（不加 --cp-kv-layout）。

    [Test Category] Functional
    [Test Target] PD prefill + mooncake KV transfer (no cp-kv-layout)
    """

    USE_LAYOUT = False


class TestNpuPdLayoutSharded(_NpuPdSmokeBase, CustomTestCase):
    """layout：--cp-kv-layout interleave-sharded-padded（KV 按 CP 分片存储）。

    [Test Category] Functional
    [Test Target] --cp-kv-layout interleave-sharded-padded / PD prefill + mooncake
    """

    USE_LAYOUT = True


def _print_benchmark_comparison():
    """两轮都跑完后，打印 baseline vs layout 的对比表。"""
    try:
        with open(_result_path("baseline")) as f:
            baseline = json.load(f)
        with open(_result_path("layout")) as f:
            layout = json.load(f)
    except FileNotFoundError as e:
        print(f"\n跳过对比：{e}（该轮未运行或失败）")
        return

    def _ratio(b, l):
        return f"{l / b:.2f}x" if b and b > 0 else "n/a"

    def _fmt(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"

    print("\n" + "=" * 20 + " baseline vs layout 基准对比 " + "=" * 20)
    print(f"{'指标':<30}{'baseline':>14}{'layout':>14}{'layout/base':>14}")
    for gauge in KV_GAUGES:
        b = baseline["kv_peak"].get(gauge)
        l = layout["kv_peak"].get(gauge)
        print(f"{gauge:<30}{_fmt(b):>14}{_fmt(l):>14}{_ratio(b, l):>14}")
    for name, label in (
        ("ttft", "TTFT median (s)"),
        ("e2e", "E2E median (s)"),
        ("decode_tok_s", "decode tok/s median"),
    ):
        b = baseline["summary"][name]["median"]
        l = layout["summary"][name]["median"]
        print(f"{label:<30}{b:>14.3f}{l:>14.3f}{_ratio(b, l):>14}")

    # GSM8K：精度 + 评测期 KV 峰值/吞吐（任一轮缺 gsm8k 结果时跳过该段）
    if "gsm8k" in baseline and "gsm8k" in layout:
        for gauge in KV_GAUGES:
            b = baseline["gsm8k"]["kv_peak"].get(gauge)
            l = layout["gsm8k"]["kv_peak"].get(gauge)
            print(f"{gauge + ' (gsm8k)':<30}{_fmt(b):>14}{_fmt(l):>14}{_ratio(b, l):>14}")
        b = baseline["gsm8k"].get("output_throughput")
        l = layout["gsm8k"].get("output_throughput")
        if b and l:
            print(f"{'gsm8k out tok/s':<30}{b:>14.3f}{l:>14.3f}{_ratio(b, l):>14}")
        b = baseline["gsm8k"]["accuracy"]
        l = layout["gsm8k"]["accuracy"]
        verdict = "OK" if abs(b - l) < 0.02 else "DIFF!"
        print(f"{'GSM8K accuracy':<30}{b:>14.3f}{l:>14.3f}{verdict:>14}")
    print(f"（cp={ATTN_CP_SIZE} 时 layout 的 KV 峰值预期约为 baseline 的一半；时延应大致持平；")
    print("  GSM8K 精度两轮应相当，layout 轮崩塌 ≈ KV 分片读写损坏）")


if __name__ == "__main__":
    unittest.main(exit=False)
    _print_benchmark_comparison()

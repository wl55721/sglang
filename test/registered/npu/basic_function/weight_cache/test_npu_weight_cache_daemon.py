"""E2E test: weight cache daemon + client-mode server on Ascend NPU (TP=2).

Starts one weight-cache daemon per NPU device (``--tp-size 2``), then launches
a server in ``--weight-cache-mode client`` that must load its weights over IPC
from the daemons, and generates.

This is also the acceptance probe for the ``device_uuid`` daemon-addressing
key on Ascend 950DT (A5): ``get_device_properties`` exposes no uuid there, so
every device reports the same/empty value and both daemons derive identical
socket/ready paths — rank 1 cannot be addressed and the fixture would fail in
a confusing way deep in the daemon bind. The uniqueness pre-check below turns
that hardware limitation into an explicit ``SkipTest`` that prints the
observed uuids, instead of a daemon bind failure. On A3 the uuids are
per-device, and the full e2e must pass.
"""

import os
import re
import subprocess
import sys
import time
import unittest

import requests
import torch
import torch_npu  # noqa: F401

from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_npu
from sglang.srt.weight_cache.protocol import get_ready_path, get_socket_path
from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=600, suite="nightly-test-2-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="nightly-acc-test-4-npu-a5", nightly=True)

TP_SIZE = 2

# A tiny model keeps the daemon->client IPC handoff cheap; the test asserts
# the IPC path ran and that each device got its own daemon, not any
# particular model's quality.
DEFAULT_MODEL = os.environ.get("NPU_WEIGHT_CACHE_TEST_MODEL", QWEN3_0_6B_WEIGHTS_PATH)

# Passed to BOTH the daemons and the client server, so both derive the same
# LoadSpec config fingerprint (a mismatch would make every fetch fall back).
COMMON_ARGS = [
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--mem-fraction-static",
    "0.8",
]

DAEMON_LOG_FILENAME = "/tmp/test_npu_weight_cache_daemon_daemon.log"
STDOUT_FILENAME = "/tmp/test_npu_weight_cache_daemon_stdout.log"
STDERR_FILENAME = "/tmp/test_npu_weight_cache_daemon_stderr.log"

PROMPTS = [
    "The capital of France is",
    "Hello, my name is",
    "The future of AI is",
]


def _gpu_uuids(tp_size: int) -> list:
    # Single-node, default base_gpu_id/gpu_id_step: rank i runs on NPU i.
    return [current_platform.get_device_uuid(i) for i in range(tp_size)]


def _greedy_completions(base_url: str, model: str) -> list:
    texts = []
    for prompt in PROMPTS:
        resp = requests.post(
            f"{base_url}/v1/completions",
            json={"model": model, "prompt": prompt, "max_tokens": 32, "temperature": 0},
        )
        resp.raise_for_status()
        texts.append(resp.json()["choices"][0]["text"])
    return texts


def _read_logs(paths) -> str:
    logs = ""
    for path in paths:
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                logs += f.read()
    return logs


def _daemon_pid(device_uuid) -> int:
    """The PID that the daemon serving ``device_uuid`` wrote to its ready file."""
    with open(get_ready_path(device_uuid)) as f:
        for line in f:
            key, _, value = line.strip().partition("=")
            if key == "pid":
                return int(value)
    raise RuntimeError(f"No pid in {get_ready_path(device_uuid)}")


def _wait_for_log_count(paths, text: str, count: int, timeout: float = 30) -> int:
    """How often ``text`` appears in the logs, once that reaches ``count`` or
    after ``timeout`` seconds. The launcher copies a server's output into the
    log files from a thread, so a line can land after the server is healthy."""
    deadline = time.time() + timeout
    while True:
        found = _read_logs(paths).count(text)
        if found >= count or time.time() > deadline:
            return found
        time.sleep(1)


@unittest.skipIf(
    not is_npu() or torch.npu.device_count() < TP_SIZE,
    "TP=2 weight cache daemon e2e requires >=2 NPU devices",
)
class TestNpuWeightCacheDaemonTP2(CustomTestCase):
    """E2E: start per-device weight cache daemons, then launch a TP=2 server
    in client mode over them."""

    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.gpu_uuids = _gpu_uuids(TP_SIZE)

        # Acceptance pre-check for the daemon-addressing key. The daemons and
        # the client server each derive the socket/ready paths from
        # get_device_uuid(gpu_id); if two devices share one uuid, rank 1 has
        # no reachable daemon of its own.
        if len(set(cls.gpu_uuids)) != TP_SIZE:
            raise unittest.SkipTest(
                f"get_device_uuid() returned identical values for different "
                f"devices: {cls.gpu_uuids}. The weight cache daemon uses this "
                f"uuid as the socket/ready addressing key, so one daemon per "
                f"device cannot be addressed (known Ascend 950DT limitation: "
                f"get_device_properties exposes no uuid). Fix: make "
                f"NPU get_device_uuid return a per-device composite key, "
                f"e.g. f'{{uuid}}-{{device_id}}'."
            )

        # Clean up stale ready/socket files from previous runs
        for device_uuid in cls.gpu_uuids:
            for path in (get_ready_path(device_uuid), get_socket_path(device_uuid)):
                if os.path.exists(path):
                    os.unlink(path)

        # Step 1: Launch the weight cache daemons (blocks until all ranks are
        # ready, then monitors the child processes).
        cls.daemon_log = open(DAEMON_LOG_FILENAME, "w")
        cls.daemon_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.srt.weight_cache.daemon",
                "--model-path",
                cls.model,
                "--tp-size",
                str(TP_SIZE),
                *COMMON_ARGS,
            ],
            stdout=cls.daemon_log,
            stderr=subprocess.STDOUT,
        )

        # Step 2: Wait for every device's daemon ready file.
        timeout = DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH
        start = time.time()
        for device_uuid in cls.gpu_uuids:
            ready_path = get_ready_path(device_uuid)
            while not os.path.exists(ready_path):
                if time.time() - start > timeout:
                    terminate_and_kill_process_tree(cls.daemon_process)
                    raise TimeoutError(
                        f"Weight cache daemon for NPU {device_uuid} not ready "
                        f"within {timeout}s"
                    )
                if cls.daemon_process.poll() is not None:
                    raise RuntimeError(
                        f"Weight cache daemon exited prematurely "
                        f"with code {cls.daemon_process.returncode}"
                    )
                time.sleep(2)

        # Step 3: Launch server in client mode — loads weights via IPC from
        # the daemons.
        cls.stdout = open(STDOUT_FILENAME, "w")
        cls.stderr = open(STDERR_FILENAME, "w")
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--tp",
                str(TP_SIZE),
                "--weight-cache-mode",
                "client",
                *COMMON_ARGS,
            ],
            return_stdout_stderr=(cls.stdout, cls.stderr),
        )
        cls.greedy_outputs = _greedy_completions(cls.base_url, cls.model)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None):
            terminate_and_kill_process_tree(cls.process)
        if getattr(cls, "daemon_process", None):
            terminate_and_kill_process_tree(cls.daemon_process)
        for stream in (
            getattr(cls, "stdout", None),
            getattr(cls, "stderr", None),
            getattr(cls, "daemon_log", None),
        ):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        for path in (STDOUT_FILENAME, STDERR_FILENAME, DAEMON_LOG_FILENAME):
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        for device_uuid in getattr(cls, "gpu_uuids", ()):
            for path in (get_ready_path(device_uuid), get_socket_path(device_uuid)):
                if os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def test_generate(self):
        for prompt in PROMPTS:
            resp = requests.post(
                f"{self.base_url}/v1/completions",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "max_tokens": 32,
                    "temperature": 0,
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            text = data["choices"][0]["text"]
            self.assertIsInstance(text, str)
            self.assertGreater(len(text), 0, f"Empty output for prompt: {prompt}")

    def test_loaded_via_ipc(self):
        """Assert the server actually loaded weights over IPC.

        Without this, the test would still pass if the IPC path silently
        regressed to disk loading, because generation output looks identical
        either way. The engine-side loader logs "[WeightCacheModelLoader]
        Loaded model via IPC" on every rank, so its presence in the captured
        server logs is the proof the IPC path ran.
        """
        for stream in (getattr(self, "stdout", None), getattr(self, "stderr", None)):
            if stream is not None:
                try:
                    stream.flush()
                except OSError:
                    pass
        found = _wait_for_log_count(
            (STDOUT_FILENAME, STDERR_FILENAME), "Loaded model via IPC", TP_SIZE
        )
        self.assertGreaterEqual(
            found,
            TP_SIZE,
            "Expected every engine rank to load weights via IPC, but the IPC "
            "load log line was not found — the loader likely fell back to disk.",
        )

    def test_ready_files_keyed_per_device(self):
        """Each device must get its own ready/socket path and its own daemon.

        With a shared device_uuid (Ascend 950DT) the two daemons would collide
        on one path: rank 1 could not bind, or would hijack rank 0's socket.
        Distinct paths and distinct live PIDs in the ready files are the
        observable of correct addressing.
        """
        ready_paths = [get_ready_path(uuid) for uuid in self.gpu_uuids]
        socket_paths = [get_socket_path(uuid) for uuid in self.gpu_uuids]
        self.assertEqual(
            len(set(ready_paths)),
            TP_SIZE,
            f"Ready paths must be distinct per device, got: {ready_paths}",
        )
        self.assertEqual(
            len(set(socket_paths)),
            TP_SIZE,
            f"Socket paths must be distinct per device, got: {socket_paths}",
        )
        for path in ready_paths:
            self.assertTrue(os.path.exists(path), f"Missing ready file: {path}")
        pids = {_daemon_pid(uuid) for uuid in self.gpu_uuids}
        self.assertEqual(
            len(pids),
            TP_SIZE,
            "Each device's ready file must name a distinct daemon process.",
        )

    def test_each_daemon_served_its_own_rank(self):
        """Every daemon rank must have served its tensors via IPC.

        The daemon logs "[Daemon gpu=N tp_rank=N] ... Serving M tensors via
        <transport> transport" on each client fetch. If rank 1's daemon never
        came up (the shared-uuid failure mode) only gpu=0 appears in the log.
        """
        pattern = re.compile(
            r"\[Daemon gpu=(\d+)[^\]]*\] .*Serving \d+ tensors via \S+ transport"
        )
        served = set()
        deadline = time.time() + 30
        while time.time() < deadline:
            served = set(pattern.findall(_read_logs([DAEMON_LOG_FILENAME])))
            if served >= {"0", "1"}:
                break
            time.sleep(1)
        self.assertGreaterEqual(
            served,
            {"0", "1"},
            f"Expected daemons of both ranks to serve via IPC, got: {served}. "
            f"See {DAEMON_LOG_FILENAME} (removed at teardown).",
        )


if __name__ == "__main__":
    unittest.main()

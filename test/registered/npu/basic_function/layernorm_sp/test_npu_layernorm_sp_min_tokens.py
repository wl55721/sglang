import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from urllib.parse import urlparse

import requests

from sglang.test.ascend.test_ascend_utils import QWEN3_8B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.few_shot_gsm8k import run_eval as run_eval_few_shot_gsm8k
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=700, suite="full-test-2-npu-a3", nightly=True)

# Marker printed by sglang.srt.layers.layernorm_sp.initialize_layernorm_sp.
# Accuracy alone cannot prove the feature ran, so the test asserts this line
# (which also echoes the --layernorm-sp-min-tokens value) appears in the log.
SP_ENABLED_MARKER = "LayerNorm sequence parallelism (SP) ENABLED"
SP_MIN_TOKENS_MARKER = "layernorm_sp_min_tokens=256"

# Printed by sp_entry_scatter on the first pass whose token count exceeds the
# threshold: proves the SP route (entry scatter -> sharded layers -> exit
# gather) was actually taken at runtime, not merely initialized. The init
# markers above cannot distinguish a silently-broken runs_sp() from a working
# one, because the replicated path also passes the GSM8K accuracy floor.
SP_FIRST_PASS_MARKER = "First LayerNorm SP pass engaged"

# Poll for the first-pass marker instead of reading the log once: the log
# record is flushed by the scheduler process shortly after the forward.
SP_MARKER_WAIT_SECS = 30

# Without --enable-layernorm-sp, setting the threshold must be rejected at
# startup by the resolution hook (arg_groups/layernorm_sp_hook.py).
NEGATIVE_VALIDATION_MSG = (
    "--layernorm-sp-min-tokens requires --enable-layernorm-sp."
)

# Threshold sized so that a 5-shot GSM8K prompt (~1k tokens) and the long
# synthetic prompt (~6k tokens) exceed it (SP path), while the short sanity
# prompt (~10 tokens) stays at or below it (replicated path).
SP_MIN_TOKENS_VALUE = 256

# GSM8K accuracy floor; the Qwen3-8B bf16 tp=2 non-SP baseline is well above.
GSM8K_ACCURACY = 0.85

NPU_COMMON_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--tp-size",
    "2",
    "--dtype",
    "bfloat16",
]

# Graphs are disabled so any threshold value is valid (the captured-bucket
# constraint in validate_layernorm_sp_min_tokens applies to graph buckets only).
# --disable-cuda-graph is no longer a CLI arg (no_cli=True); the CLI now takes
# the per-phase flags.
SP_MIN_TOKENS_ARGS = [
    "--enable-layernorm-sp",
    "--layernorm-sp-min-tokens",
    str(SP_MIN_TOKENS_VALUE),
    "--disable-prefill-cuda-graph",
    "--disable-decode-cuda-graph",
    "--mem-fraction-static",
    "0.8",
]


class TestNPULayerNormSPMinTokens(CustomTestCase):
    """Testcase: Verify --layernorm-sp-min-tokens is parsed, validated, and
    reaches the SP runtime on NPU/Ascend: the replicated path serves below the
    threshold, the SP path serves above it, and GSM8K accuracy holds with the
    threshold enabled.

    [Test Category] Parameter
    [Test Target] --layernorm-sp-min-tokens
    """

    model = QWEN3_8B_WEIGHTS_PATH
    base_url = DEFAULT_URL_FOR_TEST

    @staticmethod
    def _make_log_files():
        stdout_file = tempfile.NamedTemporaryFile(
            mode="w+", buffering=1, encoding="utf-8", delete=False
        )
        stderr_file = tempfile.NamedTemporaryFile(
            mode="w+", buffering=1, encoding="utf-8", delete=False
        )
        return stdout_file, stderr_file

    def _launch(self, other_args, stdout_file, stderr_file):
        # Files are created by the caller and kept there: a failed launch
        # (e.g. a rejected startup) raises inside popen_launch_server, and the
        # caller must still be able to read the captured logs.
        return popen_launch_server(
            self.model,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=list(other_args),
            return_stdout_stderr=(stdout_file, stderr_file),
        )

    @staticmethod
    def _read_log(stdout_file, stderr_file):
        stdout_file.seek(0)
        stderr_file.seek(0)
        return stdout_file.read() + stderr_file.read()

    def test_min_tokens_requires_layernorm_sp(self):
        # Startup must fail fast with the exact validation message, proving the
        # resolution hook validates the threshold even without SP.
        stdout_file, stderr_file = self._make_log_files()
        process = None
        server_rejected = False
        try:
            try:
                process = self._launch(
                    ["--layernorm-sp-min-tokens", str(SP_MIN_TOKENS_VALUE)]
                    + NPU_COMMON_ARGS,
                    stdout_file,
                    stderr_file,
                )
            except Exception:
                server_rejected = True
            self.assertTrue(
                server_rejected,
                "server must reject --layernorm-sp-min-tokens without "
                "--enable-layernorm-sp",
            )
            self.assertIn(
                NEGATIVE_VALIDATION_MSG,
                self._read_log(stdout_file, stderr_file),
                "startup failure did not mention the "
                "--layernorm-sp-min-tokens validation rule",
            )
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)
            for f in (stdout_file, stderr_file):
                f.close()
                os.unlink(f.name)

    def test_sp_min_tokens_engaged(self):
        stdout_file, stderr_file = self._make_log_files()
        process = self._launch(
            NPU_COMMON_ARGS + SP_MIN_TOKENS_ARGS, stdout_file, stderr_file
        )
        try:
            url = urlparse(self.base_url)

            # A short extend (~10 tokens <= threshold) takes the replicated path.
            short_resp = requests.post(
                f"{self.base_url}/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                },
            )
            self.assertEqual(short_resp.status_code, 200)
            self.assertTrue(short_resp.json()["text"].strip())

            # A long extend (~6k tokens > threshold) takes the SP path (entry
            # scatter + per-layer g/g-bar + exit gather).
            long_prompt = "The quick brown fox jumps over the lazy dog. " * 1200
            long_resp = requests.post(
                f"{self.base_url}/generate",
                json={
                    "text": long_prompt,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                },
            )
            self.assertEqual(long_resp.status_code, 200)
            self.assertTrue(long_resp.json()["text"].strip())

            # Both paths served: prove the SP feature engaged with the
            # configured threshold (not silently disabled).
            server_log = self._read_log(stdout_file, stderr_file)
            self.assertIn(
                SP_ENABLED_MARKER,
                server_log,
                "server log missing SP-enabled marker; "
                "--enable-layernorm-sp likely did not take effect",
            )
            self.assertIn(
                SP_MIN_TOKENS_MARKER,
                server_log,
                "server log missing layernorm_sp_min_tokens value; "
                "--layernorm-sp-min-tokens likely did not take effect",
            )

            # The long prompt's forward must have actually taken the SP route
            # (entry scatter + sharded layers + exit gather). Poll because the
            # scheduler flushes the log record shortly after the forward.
            deadline = time.time() + SP_MARKER_WAIT_SECS
            server_log = self._read_log(stdout_file, stderr_file)
            while SP_FIRST_PASS_MARKER not in server_log and time.time() < deadline:
                time.sleep(2)
                server_log = self._read_log(stdout_file, stderr_file)
            self.assertIn(
                SP_FIRST_PASS_MARKER,
                server_log,
                "server log missing the first-SP-pass marker; the long prompt "
                "above the threshold likely took the replicated path instead "
                "(runs_sp never returned True)",
            )

            # Functional correctness: 5-shot GSM8K prompts (~1k tokens) all
            # exceed the threshold, so the SP path carries the whole eval; a
            # broken scatter/gather corrupts hidden states and tanks accuracy.
            args = SimpleNamespace(
                num_shots=5,
                data_path=None,
                num_questions=200,
                max_new_tokens=512,
                parallel=64,
                # Plain hostname: NetworkAddress.to_url prepends the scheme
                # itself; a "http://" prefix here yields a malformed URL.
                host=url.hostname,
                port=int(url.port),
            )
            metrics = run_eval_few_shot_gsm8k(args)
            self.assertGreaterEqual(
                metrics["accuracy"],
                GSM8K_ACCURACY,
                f"GSM8K accuracy {metrics['accuracy']} below {GSM8K_ACCURACY} "
                "with --layernorm-sp-min-tokens enabled",
            )
        finally:
            terminate_and_kill_process_tree(process)
            stdout_file.close()
            stderr_file.close()
            os.unlink(stdout_file.name)
            os.unlink(stderr_file.name)


if __name__ == "__main__":
    unittest.main()

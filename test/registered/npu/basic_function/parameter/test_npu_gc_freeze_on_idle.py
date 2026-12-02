import os
import time
import unittest

import requests

from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)

# Marker printed by sglang.srt.utils.gc_utils.freeze_gc at debug level when the
# scheduler's idle freeze fires (context is always "Scheduler" there). Its
# presence proves --gc-freeze-on-idle-secs actually triggered gc.collect() +
# gc.freeze() in the scheduler process, not merely that the server started.
FREEZE_MARKER = "Freezing GC in Scheduler process"

# Freeze must fire ~3s after the last forward goes idle; allow generous slack.
IDLE_FREEZE_WAIT_SECS = 60


class TestGCFreezeOnIdle(CustomTestCase):
    """Testcase: Verify --gc-freeze-on-idle-secs triggers the scheduler idle
    freeze (gc.collect + gc.freeze) and the server keeps serving afterwards.

    [Test Category] Parameter
    [Test Target] --gc-freeze-on-idle-secs
    """

    model = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
    OUT_LOG_PATH = "./out_gc_freeze_log.txt"
    ERR_LOG_PATH = "./err_gc_freeze_log.txt"

    def _generate(self):
        resp = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
        )
        self.assertEqual(resp.status_code, 200)
        return resp

    def test_gc_freeze_on_idle(self):
        out_log_file = None
        err_log_file = None
        process = None
        try:
            out_log_file = open(self.OUT_LOG_PATH, "w+", encoding="utf-8")
            err_log_file = open(self.ERR_LOG_PATH, "w+", encoding="utf-8")
            process = popen_launch_server(
                self.model,
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                # --log-level debug makes freeze_gc log the freeze marker.
                other_args=[
                    "--gc-freeze-on-idle-secs",
                    "3",
                    "--log-level",
                    "debug",
                    "--attention-backend",
                    "ascend",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                ],
                return_stdout_stderr=(out_log_file, err_log_file),
            )

            # A request sets the scheduler's forward count, arming the idle
            # timer; the freeze fires ~3s after this forward goes idle.
            self._generate()

            # Poll for the freeze marker instead of a fixed sleep: the exact
            # moment depends on when the event loop observes idleness.
            deadline = time.time() + IDLE_FREEZE_WAIT_SECS
            log_content = ""
            while time.time() < deadline:
                out_log_file.seek(0)
                err_log_file.seek(0)
                log_content = out_log_file.read() + err_log_file.read()
                if FREEZE_MARKER in log_content:
                    break
                time.sleep(2)
            self.assertIn(
                FREEZE_MARKER,
                log_content,
                "server log missing the scheduler idle-freeze marker; "
                "--gc-freeze-on-idle-secs likely did not take effect",
            )

            # The server must still serve normally on a frozen heap.
            self._generate()
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)
            for f in (out_log_file, err_log_file):
                if f is not None:
                    f.close()
            for path in (self.OUT_LOG_PATH, self.ERR_LOG_PATH):
                if os.path.exists(path):
                    os.remove(path)


if __name__ == "__main__":
    unittest.main()

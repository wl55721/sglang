import os
import socket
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

register_npu_ci(est_time=500, suite="full-test-1-npu-a3", nightly=True)


class TestMetricsServerPort(CustomTestCase):
    """Testcase: Verify --metrics-server-port serves Prometheus /metrics on a dedicated port.

    [Test Category] Parameter
    [Test Target] --metrics-server-port

    Covers:
    1. GET/HEAD on the dedicated port return 200 with sglang: metrics.
    2. Other paths return 404 and other methods return 405 on the dedicated port.
    3. The main port no longer exposes /metrics once the dedicated port is set.
    4. An occupied --metrics-server-port fails fast before model load.
    """

    model = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
    METRICS_PORT = 18000
    BASE_ARGS = [
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]

    def _launch(
        self,
        other_args,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        return_stdout_stderr=None,
    ):
        return popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=timeout,
            other_args=list(other_args),
            return_stdout_stderr=return_stdout_stderr,
        )

    def _shutdown(self, process):
        if process is not None:
            try:
                terminate_and_kill_process_tree(process)
            except Exception:
                pass

    def test_baseline_metrics_on_main_port(self):
        # Baseline: with --enable-metrics only, /metrics stays mounted on the
        # main port. This contrasts with test_dedicated_metrics_port where
        # --metrics-server-port moves the route to the dedicated port.
        process = self._launch(self.BASE_ARGS + ["--enable-metrics"])
        try:
            resp = requests.get(f"{DEFAULT_URL_FOR_TEST}/metrics", timeout=30)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("sglang:", resp.text)

            self.assertEqual(
                requests.head(f"{DEFAULT_URL_FOR_TEST}/metrics", timeout=30).status_code,
                200,
            )
        finally:
            self._shutdown(process)

    def test_dedicated_metrics_port(self):
        # Verify /metrics moves to the dedicated port and inference still works
        process = self._launch(
            self.BASE_ARGS + ["--enable-metrics", "--metrics-server-port", self.METRICS_PORT]
        )
        try:
            metrics_url = f"http://127.0.0.1:{self.METRICS_PORT}"

            # Server is up on the main port
            health_resp = requests.get(f"{DEFAULT_URL_FOR_TEST}/health_generate", timeout=60)
            self.assertEqual(health_resp.status_code, 200)

            # Generate once so sglang: metrics are populated
            gen_resp = requests.post(
                f"{DEFAULT_URL_FOR_TEST}/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                },
                timeout=120,
            )
            self.assertEqual(gen_resp.status_code, 200)

            # Dedicated port: GET /metrics returns 200 with sglang: metrics
            resp = requests.get(f"{metrics_url}/metrics", timeout=30)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("sglang:", resp.text)

            # Dedicated port: HEAD /metrics returns 200
            self.assertEqual(
                requests.head(f"{metrics_url}/metrics", timeout=30).status_code, 200
            )

            # Dedicated port: POST /metrics returns 405 (only GET/HEAD allowed)
            self.assertEqual(
                requests.post(f"{metrics_url}/metrics", timeout=30).status_code, 405
            )

            # Dedicated port: any other path returns 404
            self.assertEqual(
                requests.get(f"{metrics_url}/health", timeout=30).status_code, 404
            )

            # Main port: /metrics route is unmounted
            self.assertEqual(
                requests.get(f"{DEFAULT_URL_FOR_TEST}/metrics", timeout=30).status_code,
                404,
            )
        finally:
            self._shutdown(process)

    def test_metrics_port_conflict_fails_fast(self):
        # Verify an occupied --metrics-server-port aborts launch before model load
        out_log_path = "./test_npu_metrics_server_port_out.txt"
        err_log_path = "./test_npu_metrics_server_port_err.txt"
        # SO_REUSEADDR + listen(): a listening holder is what a real port
        # conflict looks like. SO_REUSEADDR lets this bind succeed over the
        # TIME_WAIT connections left by test_dedicated_metrics_port (same
        # port), while the listening state still makes the server's
        # reserve_metrics_socket fail with EADDRINUSE (SO_REUSEPORT required
        # to share a listening port), keeping the fail-fast assertion intact.
        blocker = socket.socket()
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", self.METRICS_PORT))
        blocker.listen(1)
        try:
            out_log_file = open(out_log_path, "w+", encoding="utf-8")
            err_log_file = open(err_log_path, "w+", encoding="utf-8")
            process = None
            try:
                with self.assertRaises(Exception):
                    process = self._launch(
                        self.BASE_ARGS
                        + ["--enable-metrics", "--metrics-server-port", self.METRICS_PORT],
                        timeout=240,
                        return_stdout_stderr=(out_log_file, err_log_file),
                    )
            finally:
                self._shutdown(process)
                out_log_file.close()
                err_log_file.close()

            with open(err_log_path, encoding="utf-8") as err_log_file:
                err_content = err_log_file.read()
            self.assertIn("Could not bind --metrics-server-port", err_content)
        finally:
            blocker.close()
            for path in (out_log_path, err_log_path):
                if os.path.exists(path):
                    os.remove(path)


if __name__ == "__main__":
    unittest.main()

import os
import unittest

import requests

from sglang.test.ascend.test_ascend_utils import QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=400, suite="full-test-4-npu-a3", nightly=True)

# The launcher dumps the full ServerArgs at startup; this flag being True there
# proves the parameter was parsed and is active in the running server.
FLAG_MARKER = "enable_token_space_processor=True"

# Qwen3-VL is in the token-space registry
# (sglang/srt/multimodal/token_space_mm_process/models/qwen_vl.py), so with the
# flag on the server must select TokenSpaceSGLangProcessor and serve a real
# image request through it. A 1x1 PNG is enough for a functional smoke check.
TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class TestNPUTokenSpaceProcessor(CustomTestCase):
    """Testcase: Verify --enable-token-space-processor activates the token-space
    multimodal processor on NPU/Ascend and image requests are served normally.

    [Test Category] Parameter
    [Test Target] --enable-token-space-processor
    """

    model = QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH
    base_url = DEFAULT_URL_FOR_TEST
    OUT_LOG_PATH = "./out_token_space_log.txt"
    ERR_LOG_PATH = "./err_token_space_log.txt"

    def test_token_space_processor(self):
        out_log_file = None
        err_log_file = None
        process = None
        try:
            out_log_file = open(self.OUT_LOG_PATH, "w+", encoding="utf-8")
            err_log_file = open(self.ERR_LOG_PATH, "w+", encoding="utf-8")
            process = popen_launch_server(
                self.model,
                self.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--enable-token-space-processor",
                    "--trust-remote-code",
                    "--attention-backend",
                    "ascend",
                    "--device",
                    "npu",
                    "--dtype",
                    "bfloat16",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                ],
                return_stdout_stderr=(out_log_file, err_log_file),
            )

            # 1) The flag is active in the running server's configuration.
            #    /server_info returns the resolved ServerArgs dict flattened at
            #    the top level.
            resp = requests.get(f"{self.base_url}/server_info")
            self.assertEqual(resp.status_code, 200)
            server_info = resp.json()
            self.assertIs(
                server_info.get("enable_token_space_processor"),
                True,
                "/server_info does not show the flag as active: "
                f"enable_token_space_processor={server_info.get('enable_token_space_processor')}",
            )

            # 2) A real image request goes through the token-space path
            #    (placeholder expansion inside the processor) and serves fine.
            chat_resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe this image."},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{TINY_PNG_BASE64}"
                                    },
                                },
                            ],
                        }
                    ],
                    "max_tokens": 32,
                    "temperature": 0,
                },
            )
            self.assertEqual(chat_resp.status_code, 200)
            content = chat_resp.json()["choices"][0]["message"]["content"]
            self.assertTrue(content.strip())

            # 3) Belt-and-braces: the startup log echoes the flag too, and no
            #    token-space registry load error was printed.
            out_log_file.seek(0)
            err_log_file.seek(0)
            server_log = out_log_file.read() + err_log_file.read()
            self.assertIn(FLAG_MARKER, server_log)
            self.assertNotIn(
                "Ignore import error when loading",
                server_log,
                "token-space strategy registry failed to load model modules",
            )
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

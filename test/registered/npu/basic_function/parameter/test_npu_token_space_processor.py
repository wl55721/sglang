import base64
import io
import os
import unittest

import requests
from PIL import Image

from sglang.test.ascend.test_ascend_utils import QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# tp=1 (no --tp-size): Qwen3-VL-4B fits on a single A3 card, so the test
# belongs to the 1-card suite tier; the tier number is the card count.
register_npu_ci(est_time=800, suite="full-test-1-npu-a3", nightly=True)

# The launcher logs the resolved ServerArgs as a dict
# ("server_args={'enable_token_space_processor': True, ...}", see
# _server_args_for_logging); match the field name only so the check survives
# repr-format changes. The authoritative True-value assertion is the
# /server_info check below.
FLAG_MARKER = "enable_token_space_processor"

# Printed by get_mm_processor_cls when the token-space strategy is actually
# selected. Without this check an architecture-name mismatch between the
# registry and the checkpoint config would silently fall back to the legacy
# processor while /server_info still reports the flag as enabled (and the
# parity check would degenerate into legacy-vs-legacy).
TOKEN_SPACE_MARKER = "Using token-space processor"

# Qwen3-VL is in the token-space registry
# (sglang/srt/multimodal/token_space_mm_process/models/qwen_vl.py), so with the
# flag on the server must select TokenSpaceSGLangProcessor instead of the
# legacy image-space processor. The refactor's contract is bit-for-bit parity
# between the two routes, so the same greedy (temperature=0) image requests
# through both servers must produce identical outputs.
N_PROMPTS = 3

NPU_COMMON_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
]

QUESTIONS = [
    "What colors dominate this image? Answer in one short sentence.",
    "Is this image dark or bright? Answer in one short sentence.",
    "Describe the shape you see in one short sentence.",
]


def _make_images():
    """Deterministic synthetic images: distinct gradients, no external files."""
    images = []
    for hue_shift in (0, 96):
        img = Image.new("RGB", (64, 64))
        pixels = img.load()
        for x in range(64):
            for y in range(64):
                pixels[x, y] = (
                    (x * 4 + hue_shift) % 256,
                    (y * 4) % 256,
                    ((x + y) * 2 + hue_shift) % 256,
                )
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        images.append(base64.b64encode(buffer.getvalue()).decode())
    return images


class TestNPUTokenSpaceProcessor(CustomTestCase):
    """Testcase: Verify --enable-token-space-processor activates the token-space
    multimodal processor on NPU/Ascend and that the route is functionally
    equivalent to the legacy processor: identical greedy outputs.

    [Test Category] Parameter
    [Test Target] --enable-token-space-processor
    """

    model = QWEN3_VL_4B_INSTRUCT_WEIGHTS_PATH
    base_url = DEFAULT_URL_FOR_TEST
    OUT_LOG_PATH = "./out_token_space_log.txt"
    ERR_LOG_PATH = "./err_token_space_log.txt"

    def _launch(self, other_args):
        out_log_file = open(self.OUT_LOG_PATH, "w+", encoding="utf-8")
        err_log_file = open(self.ERR_LOG_PATH, "w+", encoding="utf-8")
        process = popen_launch_server(
            self.model,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=list(other_args),
            return_stdout_stderr=(out_log_file, err_log_file),
        )
        return process, out_log_file, err_log_file

    def _read_log(self, out_log_file, err_log_file):
        out_log_file.seek(0)
        err_log_file.seek(0)
        return out_log_file.read() + err_log_file.read()

    def _chat(self, image_b64, question):
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 32,
                "temperature": 0,
            },
        )
        self.assertEqual(resp.status_code, 200)
        choice = resp.json()["choices"][0]
        self.assertTrue(choice["message"]["content"].strip())
        return choice["message"]["content"], choice["finish_reason"]

    def _run_prompts(self, image_b64_list):
        outputs = []
        for index in range(N_PROMPTS):
            outputs.append(
                self._chat(image_b64_list[index % len(image_b64_list)], QUESTIONS[index])
            )
        return outputs

    def test_token_space_processor_parity(self):
        image_b64_list = _make_images()
        legacy_outputs = None
        token_space_outputs = None
        out_log_file = err_log_file = None
        process = None
        try:
            # Route 1: legacy image-space processor (flag off).
            process, out_log_file, err_log_file = self._launch(NPU_COMMON_ARGS)
            legacy_outputs = self._run_prompts(image_b64_list)
            terminate_and_kill_process_tree(process)
            process = None
            out_log_file.close()
            err_log_file.close()

            # Route 2: token-space processor (flag on).
            process, out_log_file, err_log_file = self._launch(
                ["--enable-token-space-processor"] + NPU_COMMON_ARGS
            )

            # The flag is active in the running server's configuration;
            # /server_info returns the resolved ServerArgs dict flattened at
            # the top level.
            resp = requests.get(f"{self.base_url}/server_info")
            self.assertEqual(resp.status_code, 200)
            self.assertIs(
                resp.json().get("enable_token_space_processor"),
                True,
                "/server_info does not show the flag as active: "
                f"enable_token_space_processor={resp.json().get('enable_token_space_processor')}",
            )
            token_space_outputs = self._run_prompts(image_b64_list)

            # Belt-and-braces: the startup log echoes the flag too, and the
            # token-space registry loaded the qwen_vl module. Note: several
            # benign module scanners (models registry, mm processors, dllm)
            # emit "Ignore import error when loading" for unrelated modules
            # with missing optional deps, so the check targets the token-space
            # models package specifically; a broken load would name it.
            server_log = self._read_log(out_log_file, err_log_file)
            self.assertIn(FLAG_MARKER, server_log)
            self.assertNotIn(
                "token_space_mm_process.models",
                server_log,
                "token-space strategy registry failed to load the qwen_vl module",
            )
            # The token-space processor was actually selected, not silently
            # fallen back to the legacy processor.
            self.assertIn(
                TOKEN_SPACE_MARKER,
                server_log,
                "server log missing the token-space processor selection marker; "
                "the flag is set but the legacy processor is likely still in use",
            )

            # Functional parity: both routes must produce identical outputs.
            self.assertEqual(
                legacy_outputs,
                token_space_outputs,
                "legacy and token-space routes diverged on greedy decoding; "
                f"legacy={legacy_outputs}, token_space={token_space_outputs}",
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

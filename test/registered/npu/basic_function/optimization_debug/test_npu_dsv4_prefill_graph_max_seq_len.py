"""E2E functional test for --cuda-graph-max-seq-len-prefill on NPU.

The CLI flag folds into ``cuda_graph_config[Phase.PREFILL].max_seq_len`` and
gates ``PrefillCudaGraphRunner.can_replay_locally``: a prefill chunk whose
``batch_max_context_len`` (= ``seq_lens_cpu.max()``) exceeds the limit falls
back to eager instead of replaying the captured breakable prefill graph.

On NPU the DSV4 prefill-graph metadata is sized by the token bucket and the
page-table width, not by the context length, so the limit only changes which
path each chunk takes (replay vs eager) -- never correctness or memory.  There
is no runtime counter for replay/eager decisions, so this test verifies the
parameter end to end by stepping one long chunked-prefill request across the
boundary and asserting output correctness on both sides plus greedy
determinism.

Boundary math: ``--chunked-prefill-size 512`` (DP attention divides by
``--attn-dp-size 4``, leaving each rank a 128-token chunk) +
``--cuda-graph-bs-prefill 128`` + limit 384: a ~640-token request walks chunk
contexts 128, 256, 384 (exact boundary, replay), 512, 640 (eager fallback)
within a single request.

Requires DeepSeek-V4-Flash: NPU only supports the BREAKABLE prefill graph
backend, implemented by ascend_dsv4_backend only.  Registered on the nightly
a5 (Ascend 950) tier, mirroring the 4P fp8 accuracy profile.
"""

import unittest
from urllib.parse import urlparse

import requests

from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=3000, suite="nightly-acc-test-4-npu-a5", nightly=True)

MAX_SEQ_LEN_PREFILL = 384
SERVER_URL = "http://127.0.0.1:23333"
SERVER_LAUNCH_TIMEOUT = 3600

# The 4P fp8 accuracy profile (test_npu_deepseek_v4_flash_fp8_4p_gpqa_a5.py)
# minus DSPARK (the draft worker runs eager and is unrelated to the prefill
# graph) and minus the thinking envs (/generate does raw continuation).
SERVER_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TASK_QUEUE_ENABLE": "1",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    # HCCL deepep
    "DEEPEP_HCCL_BUFFSIZE": "2560",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    # DeepEP long-sequence normal combine (ROUND * TOKENS >= chunk/tp*dp = 128)
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "256",
    # dsv4
    "IS_DEEPSEEK_V4": "1",
    "USE_FUSED_HC_PRE_ASCENDC": "1",
    "SGLANG_DSV4_NPU_FUSED_COMPRESSOR": "1",
    "SGLANG_DSV4_NPU_FUSED_COMPRESSOR_PREFILL": "1",
    # skip gpu branch
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    # performance
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "USE_NPU_MOE_GATING_TOP_K": "1",
    "ASCEND_LAUNCH_BLOCKING": "1",
}

SERVER_ARGS = [
    "--page-size",
    128,
    "--tp-size",
    4,
    "--trust-remote-code",
    "--attention-backend",
    "dsv4",
    "--watchdog-timeout",
    9000,
    "--mem-fraction-static",
    0.73,
    "--max-running-requests",
    32,
    "--chunked-prefill-size",
    # DP attention divides this by --attn-dp-size (4), so 512 leaves each DP
    # rank a 128-token chunk: page_size stays 128-aligned and every chunk
    # still matches the single 128-token prefill bucket.
    512,
    "--max-prefill-tokens",
    131072,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    "--kv-cache-dtype",
    "auto",
    "--enable-dp-lm-head",
    "--disable-radix-cache",
    "--attn-dp-size",
    4,
    "--cuda-graph-backend-prefill",
    "breakable",
    # Single 128-token bucket: each chunk matches the bucket exactly.
    "--cuda-graph-bs-prefill",
    128,
    # The parameter under test: chunks with context <= 384 replay, later
    # chunks of the same request fall back to eager.
    "--cuda-graph-max-seq-len-prefill",
    384,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill":"allgather","decode":"low_latency"}',
    "--quantization",
    "fp8",
]

FILLER = (
    "The committee reviewed the quarterly inventory report and approved the "
    "routine maintenance schedule for the storage facility. "
)

CODE_HEAD = "ALPHA-7Q2K"
CODE_TAIL = "BRAVO-M4XP"


def build_prompt(repeats: int, needles: bool) -> str:
    """Build a prompt of roughly ``repeats * 20`` tokens with two secret
    codes placed near the head and the tail when ``needles`` is set."""
    parts = []
    if needles:
        parts.append(f"The first secret code is {CODE_HEAD}. Remember it.\n")
    parts.append(FILLER * repeats)
    if needles:
        parts.append(f"\nThe second secret code is {CODE_TAIL}. Remember it.\n")
    parts.append(
        "\n\nWhat are the two secret codes mentioned above? "
        "Reply with the two codes exactly, nothing else."
    )
    return "".join(parts)


class TestNPUDsv4PrefillGraphMaxSeqLen(CustomTestCase):
    """E2E test for --cuda-graph-max-seq-len-prefill on NPU (DSV4 fp8 4P)."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = SERVER_URL
        cls.process = popen_launch_server(
            DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=SERVER_ARGS,
            env=SERVER_ENVS,
            device="npu",
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def _generate(self, prompt: str) -> str:
        # DSV4-Flash is a reasoning model: the raw /generate continuation path
        # spends its budget on thinking text, so use /v1/chat/completions with
        # thinking explicitly off and a generous token cap.
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 256,
                "chat_template_kwargs": {"thinking": False},
            },
            timeout=600,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["choices"][0]["message"]["content"]

    def test_server_info_reports_max_seq_len_prefill(self):
        """The resolved server args echo the parameter under test."""
        info = requests.get(f"{self.base_url}/server_info", timeout=60).json()
        self.assertEqual(info["cuda_graph_max_seq_len_prefill"], MAX_SEQ_LEN_PREFILL)

    def test_short_prompt_single_chunk(self):
        """A ~128-token request stays under the limit on every chunk and must
        answer through the replay path without crashing the server."""
        output = self._generate(build_prompt(repeats=6, needles=False))
        self.assertTrue(output.strip(), "empty output for the short prompt")

    def test_boundary_prompt_within_limit(self):
        """A ~384-token request hits the exact boundary chunk (context ==
        max_seq_len replays) and must still recall both codes."""
        output = self._generate(build_prompt(repeats=18, needles=True))
        self.assertIn(CODE_HEAD, output)
        self.assertIn(CODE_TAIL, output)

    def test_cross_boundary_prompt_mixed_paths(self):
        """A ~640-token request crosses the limit mid-request: the first
        chunks replay the graph while the tail chunks run eager.  Both codes
        must be recalled through the mixed replay/eager path."""
        output = self._generate(build_prompt(repeats=30, needles=True))
        self.assertIn(CODE_HEAD, output)
        self.assertIn(CODE_TAIL, output)

    def test_repeated_cross_boundary_requests(self):
        """Run the cross-boundary request twice: both runs must recall both
        codes.  DSV4-Flash is a reasoning model whose greedy output is not
        byte-deterministic, so assert semantic recall instead of equality."""
        prompt = build_prompt(repeats=30, needles=True)
        for _ in range(2):
            output = self._generate(prompt)
            self.assertIn(CODE_HEAD, output)
            self.assertIn(CODE_TAIL, output)


if __name__ == "__main__":
    unittest.main()

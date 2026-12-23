"""E2E functional test for --cuda-graph-max-seq-len-prefill on NPU with the
DeepSeek-V4-Flash W8A8 model on Ascend A3 (16 ranks).

Same contract as the a5 fp8 variant (test_npu_dsv4_prefill_graph_max_seq_len.py):
the flag folds into ``cuda_graph_config[Phase.PREFILL].max_seq_len`` and gates
``PrefillCudaGraphRunner.can_replay_locally`` -- a prefill chunk whose
``batch_max_context_len`` exceeds the limit falls back to eager instead of
replaying the captured breakable prefill graph.

The server config mirrors the A3 W8A8 accuracy profile (TP16 + attn-dp 16)
including DSPARK.  DP attention divides --chunked-prefill-size by
--attn-dp-size, so 2048 / 16 leaves each rank a 128-token chunk (page_size
aligned and equal to the single prefill bucket).

Boundary math with --cuda-graph-bs-prefill 128 + limit 384: a long request
walks chunk contexts 128, 256, 384 (exact boundary, replay), 512, 640 (eager
fallback) within a single request.  The prompt lengths are measured through the
server's /tokenize endpoint (not guessed), so the assertions hold regardless
of tokenizer drift.
"""

import unittest

import requests

from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=3600, suite="full-acc-test-16-npu-a3", nightly=True)

MAX_SEQ_LEN_PREFILL = 384
SERVER_URL = "http://127.0.0.1:23335"
SERVER_LAUNCH_TIMEOUT = 3600

# The A3 W8A8 16P accuracy profile (test_npu_deepseek_v4_flash_w8a8_8p_gpqa.py)
# kept intact, including DSPARK: on A3 the breakable prefill-graph replay path
# is only validated with the speculative profile, and dropping DSPARK hits a
# SparseFlashMlaMetadata AICPU "kernel param invalid" on replay.
SERVER_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    # skip gpu branch
    "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "False",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    # DSPARK
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    # mtp / deepep
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "DEEPEP_HCCL_BUFFSIZE": "2500",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "96",
    "DEEPEP_HYBRID_DEPLOYMENT": "1",
    # war barrier
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
}

SERVER_ARGS = [
    "--page-size",
    128,
    "--tp-size",
    16,
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--watchdog-timeout",
    9000,
    "--mem-fraction-static",
    0.62,
    "--prefill-max-requests",
    192,
    "--max-prefill-tokens",
    80000,
    "--chunked-prefill-size",
    # DP attention divides this by --attn-dp-size (16), so 2048 leaves each DP
    # rank a 128-token chunk: page_size stays 128-aligned and every chunk
    # still matches the single 128-token prefill bucket.
    2048,
    "--max-running-requests",
    192,
    "--attn-dp-size",
    16,
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill":"allgather","decode":"low_latency"}',
    "--quantization",
    "modelslim",
    "--enable-dp-lm-head",
    "--kv-cache-dtype",
    "bfloat16",
    "--load-balance-method",
    "round_robin",
    "--cuda-graph-backend-prefill",
    "breakable",
    # Single 128-token bucket: each rank's chunk matches the bucket exactly.
    "--cuda-graph-bs-prefill",
    128,
    # The parameter under test: chunks with context <= 384 replay, later
    # chunks of the same request fall back to eager.
    "--cuda-graph-max-seq-len-prefill",
    384,
    # DSPARK speculative decoding kept as in the validated A3 accuracy profile.
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    7,
    "--speculative-dspark-block-size",
    6,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    6,
    8,
    10,
    "--disable-radix-cache",
]

FILLER = (
    "The committee reviewed the quarterly inventory report and approved the "
    "routine maintenance schedule for the storage facility. "
)

CODE_HEAD = "ALPHA-7Q2K"
CODE_TAIL = "BRAVO-M4XP"


def build_prompt(repeats: int, needles: bool) -> str:
    """Build a prompt whose length is later measured by /tokenize; the
    exact tokens per ``repeat`` are irrelevant.  Places two secret codes
    near the head and the tail when ``needles`` is set."""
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


class TestNPUDsv4PrefillGraphMaxSeqLenW8A8A3(CustomTestCase):
    """E2E test for --cuda-graph-max-seq-len-prefill on NPU (DSV4 W8A8 16P A3)."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = SERVER_URL
        cls.process = popen_launch_server(
            DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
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
                "model": DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 256,
                "chat_template_kwargs": {"thinking": False},
            },
            timeout=600,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["choices"][0]["message"]["content"]

    def _token_count(self, prompt: str) -> int:
        """Measure the prompt with the server tokenizer.  ``/v1/chat/completions``
        wraps the text in the chat template (~20-40 extra tokens), so the
        boundary assertions below keep a margin on the replay side of 384."""
        response = requests.post(
            f"{self.base_url}/tokenize",
            json={"model": DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH, "prompt": prompt},
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return len(response.json()["tokens"])

    def _prompt_with_tokens(self, min_tokens: int, max_tokens: int) -> str:
        """Grow ``repeats`` until the measured prompt lands in
        [min_tokens, max_tokens]; asserts the range is reachable."""
        for repeats in range(1, 300):
            prompt = build_prompt(repeats, needles=True)
            n = self._token_count(prompt)
            if min_tokens <= n <= max_tokens:
                return prompt
        raise AssertionError(
            f"cannot build a prompt with {min_tokens}..{max_tokens} tokens"
        )

    def test_server_info_reports_max_seq_len_prefill(self):
        """The resolved server args echo the parameter under test."""
        info = requests.get(f"{self.base_url}/server_info", timeout=60).json()
        self.assertEqual(info["cuda_graph_max_seq_len_prefill"], MAX_SEQ_LEN_PREFILL)

    def test_short_prompt_single_chunk(self):
        """A short request stays well under the limit on every chunk and must
        answer through the replay path without crashing the server."""
        prompt = build_prompt(repeats=6, needles=False)
        self.assertLess(self._token_count(prompt), MAX_SEQ_LEN_PREFILL - 100)
        output = self._generate(prompt)
        self.assertTrue(output.strip(), "empty output for the short prompt")

    def test_boundary_prompt_within_limit(self):
        """A near-limit request (measured <= limit, chat-template margin
        aside) replays on every chunk and must still recall both codes."""
        prompt = self._prompt_with_tokens(250, MAX_SEQ_LEN_PREFILL - 80)
        output = self._generate(prompt)
        self.assertIn(CODE_HEAD, output)
        self.assertIn(CODE_TAIL, output)

    def test_cross_boundary_prompt_mixed_paths(self):
        """A long request (measured >= 640 tokens, so the chat-template
        overhead cannot keep it under the limit) crosses the 384 limit
        mid-request: the first chunks replay the graph while the tail chunks
        run eager.  Both codes must be recalled through the mixed
        replay/eager path."""
        prompt = self._prompt_with_tokens(640, 10_000)
        self.assertGreater(self._token_count(prompt), MAX_SEQ_LEN_PREFILL)
        output = self._generate(prompt)
        self.assertIn(CODE_HEAD, output)
        self.assertIn(CODE_TAIL, output)

    def test_repeated_cross_boundary_requests(self):
        """Run the cross-boundary request twice: both runs must recall both
        codes.  DSV4-Flash is a reasoning model whose greedy output is not
        byte-deterministic, so assert semantic recall instead of equality."""
        prompt = self._prompt_with_tokens(640, 10_000)
        for _ in range(2):
            output = self._generate(prompt)
            self.assertIn(CODE_HEAD, output)
            self.assertIn(CODE_TAIL, output)


if __name__ == "__main__":
    unittest.main()

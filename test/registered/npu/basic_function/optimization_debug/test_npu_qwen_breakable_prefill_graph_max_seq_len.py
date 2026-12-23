"""E2E functional test for --cuda-graph-max-seq-len-prefill on NPU with a
plain Transformer model (Qwen2.5-7B-Instruct, ascend attention backend).

The flag folds into ``cuda_graph_config[Phase.PREFILL].max_seq_len`` and
gates ``PrefillCudaGraphRunner.can_replay_locally``: a prefill chunk whose
``batch_max_context_len`` exceeds the limit falls back to eager instead of
replaying the captured breakable prefill graph.

Unlike the DSV4 variant (test_npu_dsv4_prefill_graph_max_seq_len.py), the
ascend attention backend does NOT opt into the captured-metadata contract
(``use_captured_forward_metadata_for_breakable_cuda_graph`` stays False), so
every replay rebuilds forward metadata through the generic
``init_forward_metadata`` path.  The max_seq_len gate itself is backend
independent.  NOTE: there is no existing NPU e2e precedent for capturing a
breakable prefill graph on a plain Transformer, so the capture-time behavior
on Ascend is not yet validated by this repo's CI.

Boundary math with --chunked-prefill-size 128 + --cuda-graph-bs-prefill 128
+ limit 384: a long request walks chunk contexts 128, 256, 384 (exact
boundary, replay), 512, 640 (eager fallback) within a single request.  The
prompt lengths are measured through the server's /tokenize endpoint (not
guessed), so the assertions hold regardless of tokenizer drift.
"""

import unittest

import requests

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=900, suite="full-test-2-npu-a3", nightly=True)

MODEL_PATH = "/root/.cache/modelscope/hub/models/Qwen/Qwen2.5-7B-Instruct"
SERVER_URL = "http://127.0.0.1:23334"
MAX_SEQ_LEN_PREFILL = 384

SERVER_ARGS = [
    "--trust-remote-code",
    "--mem-fraction-static",
    0.8,
    "--attention-backend",
    "ascend",
    "--tp-size",
    2,
    "--chunked-prefill-size",
    128,
    "--cuda-graph-backend-prefill",
    "breakable",
    # Single 128-token bucket: each chunk matches the bucket exactly.
    "--cuda-graph-bs-prefill",
    128,
    # The parameter under test: chunks with context <= 384 replay, later
    # chunks of the same request fall back to eager.
    "--cuda-graph-max-seq-len-prefill",
    384,
]

FILLER = (
    "The committee reviewed the quarterly inventory report and approved the "
    "routine maintenance schedule for the storage facility. "
)

CODE_HEAD = "ALPHA-7Q2K"
CODE_TAIL = "BRAVO-M4XP"


def build_prompt(repeats: int, needles: bool) -> str:
    """Build a prompt of roughly ``repeats * 28`` tokens with two secret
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


class TestNPUQwenBreakablePrefillGraphMaxSeqLen(CustomTestCase):
    """E2E test for --cuda-graph-max-seq-len-prefill on NPU (Qwen 7B)."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = SERVER_URL
        cls.process = popen_launch_server(
            MODEL_PATH,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=SERVER_ARGS,
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)

    def _generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 48,
                },
            },
            timeout=600,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["text"]

    def _token_count(self, prompt: str) -> int:
        """Measure the prompt with the server tokenizer.  ``/generate`` wraps
        the text in the chat template (~20-40 extra tokens), so the boundary
        assertions below keep a margin on both sides of the 384 limit."""
        response = requests.post(
            f"{self.base_url}/tokenize",
            json={"model": MODEL_PATH, "prompt": prompt},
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
        answer without crashing the server."""
        prompt = build_prompt(repeats=4, needles=False)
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

    def test_greedy_determinism_across_boundary(self):
        """Repeating the cross-boundary request with greedy sampling must be
        byte-identical despite chunks taking different paths."""
        prompt = self._prompt_with_tokens(640, 10_000)
        self.assertEqual(self._generate(prompt), self._generate(prompt))


if __name__ == "__main__":
    unittest.main()

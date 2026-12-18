"""CPU unit checks for the ``--cp-kv-layout zigzag-sharded-padded`` strategy.

Covers the virtual-id projection algebra (against a plain-Python oracle), the
allocation accounting helpers' group-alignment invariants, layout registration
and kind gating, the owned-rows-only KV store of ``materialize_full_kv``, and
the PD-prefill-only startup validation.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.arg_groups import parallel_hook
from sglang.srt.connector import ConnectorType
from sglang.srt.layers.cp.base import (
    ContextParallelStrategyKind,
    get_cp_strategy,
    init_cp_strategy,
    register_cp_kv_layout,
)
from sglang.srt.layers.cp.utils import (
    from_cp_sharded_expanded_indices,
    get_cp_sharded_padded_allocation_lengths,
    get_cp_sharded_padded_allocation_tokens,
    get_cp_sharded_padded_available_tokens,
    get_cp_sharded_padded_cache_transfer_indices,
    get_cp_sharded_padded_chunk_tokens,
)
from sglang.srt.layers.cp.zigzag_sharded import ZigzagShardedPaddedCPStrategy
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The NPU platform module registers this layout only when torch.npu exists;
# register it unconditionally here so CPU CI exercises the strategy.
register_cp_kv_layout(
    "zigzag-sharded-padded",
    ZigzagShardedPaddedCPStrategy,
    kind=ContextParallelStrategyKind.ZIGZAG,
)

PAGE_SIZE = 4
CP_SIZE = 3


def _virtual_ids(num_pages: int, page_size: int = PAGE_SIZE) -> torch.Tensor:
    """Virtual ids ``l * p + off`` for pages ``l = 1..num_pages``."""
    pages = torch.arange(1, num_pages + 1).repeat_interleave(page_size)
    offsets = torch.arange(page_size).repeat(num_pages)
    return pages * page_size + offsets


def _reset_strategy():
    init_cp_strategy(enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag")


class _ShardedStrategyTestCase(CustomTestCase):
    """Bind the sharded strategy and pin the page size the helpers read."""

    def setUp(self):
        init_cp_strategy(
            enable_prefill_cp=True,
            cp_size=CP_SIZE,
            cp_strategy="zigzag",
            cp_kv_layout="zigzag-sharded-padded",
        )
        schedule = SimpleNamespace(page_size=PAGE_SIZE)
        self._utils_schedule = patch(
            "sglang.srt.layers.cp.utils.get_schedule", return_value=schedule
        )
        self._sharded_schedule = patch(
            "sglang.srt.layers.cp.zigzag_sharded.get_schedule", return_value=schedule
        )
        self._utils_schedule.start()
        self._sharded_schedule.start()

    def tearDown(self):
        self._utils_schedule.stop()
        self._sharded_schedule.stop()
        _reset_strategy()


class TestProjectionMath(_ShardedStrategyTestCase):
    def test_owned_projection_matches_oracle(self):
        """Owned page ``l`` (rank ``(l-1) % c``) lands at local page ``ceil(l/c)``."""
        c, p = CP_SIZE, PAGE_SIZE
        num_pages = 10
        virtual = _virtual_ids(num_pages)
        pages = virtual // p
        offsets = virtual % p
        for rank in range(c):
            with get_parallel().override(attn_cp_rank=rank, attn_cp_size=c):
                owned = (pages - 1) % c == rank
                projected = get_cp_sharded_padded_cache_transfer_indices(
                    virtual[owned]
                )
                expected = (
                    (pages[owned] + c - 1) // c
                ) * p + offsets[owned]
                self.assertTrue(
                    torch.equal(projected, expected),
                    f"rank {rank}: {projected.tolist()} != {expected.tolist()}",
                )

    def test_owned_projection_is_injective_per_rank(self):
        """One owned page per group: a rank's projected rows never collide."""
        c, p = CP_SIZE, PAGE_SIZE
        virtual = _virtual_ids(10)
        pages = virtual // p
        for rank in range(c):
            with get_parallel().override(attn_cp_rank=rank, attn_cp_size=c):
                owned = (pages - 1) % c == rank
                projected = get_cp_sharded_padded_cache_transfer_indices(
                    virtual[owned]
                )
                self.assertEqual(
                    projected.unique().numel(), projected.numel(), f"rank {rank}"
                )

    def test_expand_roundtrip_restores_every_group_page(self):
        """A complete local page k expands to group c*k's virtual ids, each of
        which projects back to k's rows."""
        c, p = CP_SIZE, PAGE_SIZE
        k = 2
        rows = k * p + torch.arange(p)
        expanded = from_cp_sharded_expanded_indices(rows)
        self.assertEqual(expanded.numel(), c * p)
        for col in range(c):
            chunk = expanded[col * p : (col + 1) * p]
            expected_page = (k - 1) * c + 1 + col
            self.assertTrue(
                torch.equal(chunk // p, torch.full((p,), expected_page))
            )
            self.assertTrue(
                torch.equal(
                    get_cp_sharded_padded_cache_transfer_indices(chunk), rows
                )
            )

    def test_nonpositive_sentinels_pass_through(self):
        sentinels = torch.tensor([-1, 0], dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                get_cp_sharded_padded_cache_transfer_indices(sentinels), sentinels
            )
        )


class TestAllocationAccounting(_ShardedStrategyTestCase):
    def test_lengths_are_local_page_multiples(self):
        c, p = CP_SIZE, PAGE_SIZE
        group = c * p
        for value in [0, 1, p, group, group + 1, 3 * group + 2]:
            self.assertEqual(
                get_cp_sharded_padded_allocation_lengths(value),
                ((value + group - 1) // group) * p,
            )

    def test_tokens_are_whole_groups(self):
        c, p = CP_SIZE, PAGE_SIZE
        group = c * p
        for prefix, extend in [(0, 0), (0, group + 3), (group, 2), (2 * group - 1, 1)]:
            tokens = get_cp_sharded_padded_allocation_tokens(
                extend, prefix_tokens=prefix
            )
            manual = (
                (prefix + extend + group - 1) // group * group
                - (prefix + group - 1) // group * group
            )
            self.assertEqual(tokens, manual)
            self.assertEqual(tokens % group, 0)

    def test_chunk_tokens_preserve_prefix_tail(self):
        c, _ = CP_SIZE, PAGE_SIZE
        group = c * PAGE_SIZE
        for prefix, value in [(0, 5), (0, group + 1), (3, group), (group - 2, 4)]:
            chunk = get_cp_sharded_padded_chunk_tokens(value, prefix_tokens=prefix)
            self.assertLessEqual(chunk, max(value, 0))
            tail = (prefix + group - 1) // group * group - prefix
            if chunk > tail:
                self.assertEqual((chunk - tail) % group, 0)
            else:
                self.assertEqual(chunk, tail)

    def test_available_tokens_stay_within_one_group(self):
        c, _ = CP_SIZE, PAGE_SIZE
        group = c * PAGE_SIZE
        for value in [0, 1, group, 2 * group + 5]:
            available = get_cp_sharded_padded_available_tokens(value)
            self.assertGreaterEqual(available, value)
            self.assertLess(available, value + group)


class TestRegistrationAndKind(CustomTestCase):
    def tearDown(self):
        _reset_strategy()

    def test_layout_in_choices_and_strategy_bound(self):
        from sglang.srt.arg_groups.choices import CP_KV_LAYOUT_CHOICES

        self.assertIn("zigzag-sharded-padded", CP_KV_LAYOUT_CHOICES)
        init_cp_strategy(
            enable_prefill_cp=True,
            cp_size=2,
            cp_strategy="zigzag",
            cp_kv_layout="zigzag-sharded-padded",
        )
        strategy = get_cp_strategy()
        self.assertIsInstance(strategy, ZigzagShardedPaddedCPStrategy)
        self.assertEqual(strategy.name, "zigzag-sharded-padded")
        self.assertTrue(strategy.cp_kv_sharded)
        # A local-decode fallback would read missing rows, so short extend
        # batches must stay on CP.
        self.assertTrue(strategy._short_requests_allowed)

    def test_interleave_strategy_is_rejected(self):
        with self.assertRaises(ValueError):
            init_cp_strategy(
                enable_prefill_cp=True,
                cp_size=2,
                cp_strategy="interleave",
                cp_kv_layout="zigzag-sharded-padded",
            )


class TestMaterializeOwnedRows(_ShardedStrategyTestCase):
    def _materialize(self, rank: int, n_tokens: int, window_locs=None):
        c, p = CP_SIZE, PAGE_SIZE
        idx = torch.arange(n_tokens)
        pages = idx // p + 1
        offsets = idx % p
        out_cache_loc = pages * p + offsets
        key = torch.arange(n_tokens, dtype=torch.float32).reshape(-1, 1)
        value = (torch.arange(n_tokens, dtype=torch.float32) + 1000).reshape(-1, 1)
        forward_batch = SimpleNamespace(
            out_cache_loc=out_cache_loc,
            attn_cp_metadata=SimpleNamespace(total_seq_lens=n_tokens),
        )
        fake_layer = SimpleNamespace(layer_id=0, k_scale=None, v_scale=None)
        store = Mock()
        kv_layers = Mock()
        # The router hands back a per-layer target whose .store method does
        # the write; track the .store call itself, not the target object.
        kv_layers.layer.return_value.store = store
        with get_parallel().override(attn_cp_rank=rank, attn_cp_size=c):
            strategy = get_cp_strategy()
            # Identity gather: the full-sequence KV is the local rows' order.
            strategy.gather_kv_cache = Mock(
                return_value=torch.cat([key, value], dim=-1)
            )
            with patch(
                "sglang.srt.layers.cp.zigzag_sharded.get_kv_layers",
                return_value=kv_layers,
            ):
                strategy.materialize_full_kv(
                    forward_batch,
                    layer=fake_layer,
                    k=key,
                    v=value,
                    window_locs=window_locs,
                )
        return idx, pages, offsets, store

    def test_store_writes_only_owned_projected_rows(self):
        c, p = CP_SIZE, PAGE_SIZE
        n_tokens = 5 * c * p
        for rank in range(c):
            with self.subTest(rank=rank):
                idx, pages, offsets, store = self._materialize(rank, n_tokens)
                store.assert_called_once()
                gather_idx = idx[(pages - 1) % c == rank]
                expected_rows = (
                    (pages[gather_idx] + c - 1) // c
                ) * p + offsets[gather_idx]
                _, loc, key_arg, value_arg, k_scale, v_scale = store.call_args[0]
                self.assertTrue(loc.physical)
                self.assertEqual(loc.loc.tolist(), expected_rows.tolist())
                self.assertTrue(
                    torch.equal(key_arg, torch.arange(n_tokens, dtype=torch.float32)
                                 .reshape(-1, 1)[gather_idx])
                )
                self.assertTrue(
                    torch.equal(
                        value_arg,
                        (torch.arange(n_tokens, dtype=torch.float32) + 1000)
                        .reshape(-1, 1)[gather_idx],
                    )
                )
                self.assertIsNone(k_scale)
                self.assertIsNone(v_scale)

    def test_window_sub_pools_are_rejected(self):
        with self.assertRaises(NotImplementedError):
            self._materialize(0, PAGE_SIZE, window_locs=torch.zeros(1, dtype=torch.long))


class TestPrefillOnlyValidation(CustomTestCase):
    """The sharded layout serves PD prefill workers; decode refises to boot."""

    def tearDown(self):
        _reset_strategy()

    @staticmethod
    def _cfg(disaggregation_mode, transfer_backend):
        return SimpleNamespace(
            model_path="/tmp/model",
            enable_prefill_cp=True,
            cp_strategy="zigzag",
            cp_kv_layout="zigzag-sharded-padded",
            attn_cp_size=2,
            attn_dp_size=1,
            tp_size=2,
            moe_dp_size=1,
            ep_size=1,
            dcp_size=1,
            pp_size=1,
            enable_unified_memory=False,
            enable_aiter_allreduce_fusion=False,
            enable_dsa_cache_layer_split=False,
            disaggregation_mode=disaggregation_mode,
            disaggregation_transfer_backend=transfer_backend,
        )

    def _handle(self, cfg):
        with (
            patch.object(parallel_hook, "run_hook", lambda fn, args: None),
            patch.object(parallel_hook, "resolving_view", lambda args: cfg),
            patch.object(parallel_hook, "resolved_view", lambda args: cfg),
            patch.object(
                parallel_hook, "parse_connector_type", lambda path: ConnectorType.INSTANCE
            ),
        ):
            parallel_hook.handle_context_parallelism(cfg)

    def test_non_prefill_modes_are_rejected(self):
        for mode in (None, "decode"):
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    self._handle(self._cfg(mode, "mooncake"))

    def test_non_mooncake_backends_are_rejected(self):
        for backend in ("nixl", "ascend", "fake"):
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    self._handle(self._cfg("prefill", backend))

    def test_prefill_mooncake_is_accepted(self):
        self._handle(self._cfg("prefill", "mooncake"))
        strategy = get_cp_strategy()
        self.assertIsInstance(strategy, ZigzagShardedPaddedCPStrategy)


class TestConnShardFilter(CustomTestCase):
    """The PD send filter branch in conn.py: virtual 1-based pages map to
    this rank's local pages (ceil(l/c)) with full-range send positions."""

    @staticmethod
    def _prepare(rank, c, pages, *, num_pages=None, cp_sharded=True):
        from sglang.srt.disaggregation.common.conn import CommonKVSender

        fake = SimpleNamespace(
            kv_mgr=SimpleNamespace(
                kv_shard_size=1,
                cp_sharded_kv_layout=cp_sharded,
                enable_all_cp_ranks_for_transfer=False,
                is_dummy_cp_rank=False,
                attn_cp_rank=rank,
                attn_cp_size=c,
            ),
            curr_idx=0,
            num_kv_indices=num_pages if num_pages is not None else len(pages),
        )
        return CommonKVSender._prepare_send_indices(
            fake, np.asarray(pages, dtype=np.int32)
        )

    def test_owned_pages_map_to_ceil_and_keep_positions(self):
        c = CP_SIZE
        pages = list(range(1, 13))  # 12 virtual 1-based pages
        for rank in range(c):
            with self.subTest(rank=rank):
                out, positions, is_last, skip = self._prepare(rank, c, pages)
                expected_pages = [
                    (l + c - 1) // c for l in pages if (l - 1) % c == rank
                ]
                expected_pos = [
                    i for i, l in enumerate(pages) if (l - 1) % c == rank
                ]
                self.assertEqual(out.tolist(), expected_pages)
                self.assertEqual(np.asarray(positions).tolist(), expected_pos)
                self.assertTrue(is_last)
                self.assertFalse(skip)

    def test_empty_non_last_chunk_skips(self):
        # Pages 1 and 2 belong to ranks 0 and 1; rank 2 owns nothing.
        out, positions, is_last, skip = self._prepare(
            2, CP_SIZE, [1, 2], num_pages=10
        )
        self.assertEqual(out.tolist(), [])
        self.assertFalse(is_last)
        self.assertTrue(skip)

    def test_empty_last_chunk_still_sends(self):
        out, positions, is_last, skip = self._prepare(2, CP_SIZE, [1, 2])
        self.assertEqual(out.tolist(), [])
        self.assertTrue(is_last)
        self.assertFalse(skip)

    def test_non_sharded_sender_passes_through(self):
        pages = list(range(1, 5))
        out, index_slice, is_last, skip = self._prepare(
            0, 2, pages, cp_sharded=False
        )
        self.assertEqual(out.tolist(), pages)
        self.assertEqual((index_slice.start, index_slice.stop), (0, len(pages)))
        self.assertTrue(is_last)
        self.assertFalse(skip)


class TestShardedModelGating(CustomTestCase):
    """Non-DSA MLA / compressed-KV / QSA / CP-TP-sharing models refuse the
    sharded layout at startup: their CP attention never reaches an Ascend
    gather-read and would silently read holes in a sharded pool. A kpool=1
    DSA model is accepted on NPU (forward_sparse and the NPU indexer rebuild
    the full view per layer); off-NPU DSA and kpool>1 stay refused."""

    def tearDown(self):
        _reset_strategy()

    @staticmethod
    def _model_config(arch, index_kpool=None):
        from sglang.srt.configs.model_config import AttentionArch

        if arch == "mla":
            attention_arch = AttentionArch.MLA
            hf_config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        elif arch == "ml4":
            # Mistral Large 4 is a DSA-family arch (index_topk driven) whose
            # KV-sharing layers read another layer's cache.
            attention_arch = AttentionArch.MLA
            hf_config = SimpleNamespace(
                architectures=["MistralLarge4ForCausalLM"], index_topk=2048
            )
            if index_kpool is not None:
                hf_config.index_kpool = index_kpool
        elif arch == "dsa":
            attention_arch = AttentionArch.MLA
            hf_config = SimpleNamespace(
                architectures=["GlmMoeDsaForCausalLM"], index_topk=2048
            )
            if index_kpool is not None:
                hf_config.index_kpool = index_kpool
        else:
            attention_arch = AttentionArch.MHA
            hf_config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        return SimpleNamespace(
            attention_arch=attention_arch,
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            is_multimodal=False,
        )

    def _handle(self, arch, cp_tp_group_sharing=False, index_kpool=None):
        cfg = SimpleNamespace(
            model_path="/tmp/model",
            enable_prefill_cp=True,
            cp_strategy="zigzag",
            cp_kv_layout="zigzag-sharded-padded",
            attn_cp_size=2,
            attn_dp_size=1,
            tp_size=2,
            moe_dp_size=1,
            ep_size=1,
            dcp_size=1,
            pp_size=1,
            enable_unified_memory=False,
            enable_aiter_allreduce_fusion=False,
            enable_dsa_cache_layer_split=False,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            enable_cp_tp_group_sharing=cp_tp_group_sharing,
        )
        from sglang.srt.connector import ConnectorType

        with (
            patch.object(parallel_hook, "run_hook", lambda fn, args: None),
            patch.object(
                parallel_hook,
                "parse_connector_type",
                lambda path: ConnectorType.FS,
            ),
            patch.object(parallel_hook, "resolving_view", lambda args: cfg),
            patch.object(parallel_hook, "resolved_view", lambda args: cfg),
            patch.object(parallel_hook, "declare_resolution", lambda *a, **k: None),
            patch.object(
                parallel_hook,
                "resolve_cp_tp_group_sharing",
                lambda *a, **k: None,
            ),
            patch.object(
                parallel_hook,
                "model_config_of",
                lambda args: self._model_config(arch, index_kpool),
            ),
        ):
            parallel_hook.handle_context_parallelism(cfg)

    def test_mla_models_are_rejected(self):
        with self.assertRaises(ValueError):
            self._handle("mla")

    def test_dsa_models_are_rejected(self):
        # Off-NPU (this CPU host) DSA has no sharded read path.
        with self.assertRaises(ValueError):
            self._handle("dsa")

    def test_npu_kpool1_dsa_model_is_accepted(self):
        fake_npu = SimpleNamespace(is_npu=True, is_hip=False)
        with patch.object(parallel_hook, "get_platform", lambda: fake_npu):
            self._handle("dsa")
        strategy = get_cp_strategy()
        self.assertIsInstance(strategy, ZigzagShardedPaddedCPStrategy)

    def test_npu_kpool_compressed_dsa_model_is_rejected(self):
        fake_npu = SimpleNamespace(is_npu=True, is_hip=False)
        with patch.object(parallel_hook, "get_platform", lambda: fake_npu):
            with self.assertRaises(ValueError):
                self._handle("dsa", index_kpool=4)

    def test_npu_ml4_dsa_model_is_rejected(self):
        # Mistral Large 4's KV-sharing layers read another layer's cache, so
        # it stays out of the sharded layout even at kpool=1 (mirrors the
        # --enable-dsa-cache-layer-split refusal in the model file).
        fake_npu = SimpleNamespace(is_npu=True, is_hip=False)
        with patch.object(parallel_hook, "get_platform", lambda: fake_npu):
            with self.assertRaises(ValueError):
                self._handle("ml4")

    def test_layer_split_is_rejected(self):
        cfg = SimpleNamespace(
            model_path="/tmp/model",
            enable_prefill_cp=True,
            cp_strategy="zigzag",
            cp_kv_layout="zigzag-sharded-padded",
            attn_cp_size=2,
            attn_dp_size=1,
            tp_size=2,
            moe_dp_size=1,
            ep_size=1,
            dcp_size=1,
            pp_size=1,
            enable_unified_memory=False,
            enable_aiter_allreduce_fusion=False,
            enable_dsa_cache_layer_split=True,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            enable_cp_tp_group_sharing=False,
        )
        from sglang.srt.connector import ConnectorType

        with (
            patch.object(parallel_hook, "run_hook", lambda fn, args: None),
            patch.object(
                parallel_hook,
                "parse_connector_type",
                lambda path: ConnectorType.FS,
            ),
            patch.object(parallel_hook, "resolving_view", lambda args: cfg),
            patch.object(parallel_hook, "resolved_view", lambda args: cfg),
            patch.object(parallel_hook, "declare_resolution", lambda *a, **k: None),
            patch.object(
                parallel_hook,
                "resolve_cp_tp_group_sharing",
                lambda *a, **k: None,
            ),
            patch.object(
                parallel_hook,
                "model_config_of",
                lambda args: self._model_config("gqa"),
            ),
        ):
            with self.assertRaises(ValueError):
                parallel_hook.handle_context_parallelism(cfg)

    def test_cp_tp_group_sharing_is_rejected(self):
        with self.assertRaises(ValueError):
            self._handle("gqa", cp_tp_group_sharing=True)

    def test_gqa_model_with_prefill_mooncake_is_accepted(self):
        self._handle("gqa")
        strategy = get_cp_strategy()
        self.assertIsInstance(strategy, ZigzagShardedPaddedCPStrategy)


if __name__ == "__main__":
    unittest.main()

# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Zigzag context parallel strategy with page-interleaved rank-local KV storage.

This is the ``--cp-kv-layout zigzag-sharded-padded`` layout: the compute
geometry is plain zigzag CP, but each CP rank persists only its stripe of
every logical page group, so per-rank KV memory drops by roughly
``(cp_size - 1) / cp_size`` for long prefill sequences.

Id-space contract (shared with ``layers/cp/utils.py``):

* ``req_to_token`` holds VIRTUAL ids ``l * p + off`` (``l`` = 1-based
  virtual page, ``p`` = page size, ``off`` in ``[0, p)``). The forward's
  ``out_cache_loc`` is that write window after ``IterationIds.bind``'s
  rank-local write mapping: an owned row holds its physical row, any other
  row the sink (0), and ``out_cache_loc_virtual`` keeps the virtual ids.
* Virtual page ``l`` is owned by CP rank ``(l - 1) % c`` and lives on that
  rank at 1-based physical page ``ceil(l / c)``; the rank-agnostic physical
  token row is ``get_cp_sharded_padded_cache_transfer_indices``'s output
  ``((l + c - 1) // c) * p + off``.
* Every rank's allocator hands out the same physical pages for the same
  requests (SPMD), and a request's owned columns cycle ``rank, rank + c,
  ...`` through its logical pages, so column ``j`` of the request's page
  table belongs to rank ``j % c`` at that rank's ``j // c``-th owned slot.

Only the KV write path differs from the parent strategy: the gathered
full-sequence KV is filtered to this rank's owned rows and projected to
local physical rows before the store. The read side is the attention
backend's job: it must gather the per-rank stripes back into a virtual
full-sequence view (see the Ascend FIA ``do_cp_attn_fia`` path), so this
layout is only valid on backends that implement it, and only on PD prefill
workers (a local decode/verify read would miss ``(c-1)/c`` of every group).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.srt.layers.cp.base import (
    ContextParallelStrategyKind,
    cp_debug_dump,
    cp_debug_dump_pending,
    cp_debug_dump_rows,
)
from sglang.srt.layers.cp.zigzag import ZigzagCPStrategy
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_kv_layers
from sglang.srt.runtime_context import get_schedule

logger = logging.getLogger(__name__)


class ZigzagShardedPaddedCPStrategy(ZigzagCPStrategy):
    """Zigzag CP whose KV pool pages are page-interleaved across CP ranks."""

    name = "zigzag-sharded-padded"
    kind = ContextParallelStrategyKind.ZIGZAG
    cp_kv_sharded = True

    def __init__(self, cp_size: int):
        super().__init__(cp_size)
        # The local pool holds 1/cp_size of every group, so a non-CP extend
        # fallback would read it through a full-sequence page table and
        # corrupt. Keep short extend batches on CP instead of falling back.
        self.allow_short_requests()

    def can_apply(self, num_tokens: int, forward_batch) -> bool:
        # Unlike the parent, never fall back to a non-CP extend: with
        # rank-local storage any fallback reads missing rows. Every
        # context-parallel extend batch runs through CP; empty zigzag blocks
        # on some ranks are the backend's contract (allow_short_requests).
        if self.cp_size <= 1:
            return False
        forward_mode = getattr(forward_batch, "forward_mode", None)
        if forward_mode is None or not forward_mode.is_context_parallel_extend():
            return False
        return self._prefill_backend_supports_cp()

    def _owned_write_rows(
        self, forward_batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The batch's owned gathered-row ids, their virtual ids, and rows.

        Row ``i`` of the gathered full-sequence KV is logical position ``i``
        of the extend batch. ``IterationIds.bind`` has localized
        ``out_cache_loc`` into the pool's write plan: an owned row holds its
        physical row (``ceil(v / c) * p + off`` for its virtual id ``v``),
        any other row the sink (0), so ownership is ``loc > 0`` and the rows
        need no further projection. ``out_cache_loc_virtual`` keeps the
        virtual ids for the dump; without it (a graph replay batch), they
        are inverted back from the owned rows, whose column is this rank.
        """
        n = int(forward_batch.attn_cp_metadata.total_seq_lens)
        loc = forward_batch.out_cache_loc[:n]
        assert loc.shape[0] >= n, (
            f"{self.name}: out_cache_loc has {loc.shape[0]} rows < live "
            f"tokens {n}; padding must sit at the tail of out_cache_loc"
        )
        owned = loc > 0
        gather_idx = torch.nonzero(owned, as_tuple=False).squeeze(-1)
        rows = loc[gather_idx]
        virtual_loc = getattr(forward_batch, "out_cache_loc_virtual", None)
        if virtual_loc is not None:
            virtual_loc = virtual_loc[:n][gather_idx].to(torch.int64)
        else:
            p = get_schedule().page_size
            virtual_loc = (
                (rows.to(torch.int64) // p - 1) * self.cp_size
                + 1
                + self.cp_rank
            ) * p + rows.to(torch.int64) % p
        return gather_idx, virtual_loc, rows

    def materialize_full_kv(
        self,
        forward_batch,
        layer: Any = None,
        k: Any = None,
        v: Any = None,
        window_locs: Optional[Any] = None,
    ) -> Any:
        if window_locs is not None:
            raise NotImplementedError(
                f"{self.name} does not support hybrid SWA window sub-pools: "
                "their window write targets assume full local pages."
            )
        k_dim = k.shape[-1]
        v_dim = v.shape[-1]
        kv_cache = torch.cat([k, v], dim=-1).contiguous()
        key_cache_full, value_cache_full = self.gather_kv_cache(
            kv_cache, forward_batch
        ).split([k_dim, v_dim], dim=-1)
        gather_idx, virtual_loc, rows = self._owned_write_rows(forward_batch)
        k_owned = key_cache_full[gather_idx].contiguous()
        v_owned = value_cache_full[gather_idx].contiguous()
        get_kv_layers().layer(layer.layer_id).store(
            layer,
            # rows are projected physical ids produced outside any write
            # plan, hence explicitly marked physical.
            KVWriteLoc(rows, physical=True),
            k_owned,
            v_owned,
            layer.k_scale,
            layer.v_scale,
        )
        # Debug dump: the owned write rows with their virtual->physical
        # projection and the pool rows they landed at, for the sharded-layout
        # write-side check (cross-rank union vs the default-layout dump).
        n = int(forward_batch.attn_cp_metadata.total_seq_lens)
        if cp_debug_dump_pending("cpdump_write_sharded", n):
            rows_n = min(cp_debug_dump_rows(), int(rows.shape[0]))
            pool_k, pool_v = get_kv_layers().layer(layer.layer_id).kv()
            page = get_schedule().page_size
            cp_debug_dump(
                "cpdump_write_sharded",
                n,
                {
                    "logical_idx": gather_idx[:rows_n],
                    "virtual_loc": virtual_loc[:rows_n],
                    "physical_rows": rows[:rows_n],
                    "kv_src_k": k_owned[:rows_n],
                    "kv_src_v": v_owned[:rows_n],
                    "pool_k": pool_k[rows[:rows_n]],
                    "pool_v": pool_v[rows[:rows_n]],
                    # The write plan's page sequence (one int per page of the
                    # batch's localized out_cache_loc: an owned page at its
                    # physical row, the rest the sink) ...
                    "loc_pages": (
                        forward_batch.out_cache_loc[:n:page].to(torch.int64) // page
                    ),
                    # ... and the plan's virtual-page mirror, rank-agnostic:
                    # the ground truth for cross-rank SPMD comparison.
                    "virtual_pages": (
                        forward_batch.out_cache_loc_virtual[:n:page].to(torch.int64)
                        // page
                        if getattr(forward_batch, "out_cache_loc_virtual", None)
                        is not None
                        else None
                    ),
                    # Per-128-token-block non-zero flag of the gathered KV
                    # source: pinpoints a truncation (e.g. zeros from some
                    # token on) without dumping the whole tensor.
                    "src_pages_nz": (
                        key_cache_full[:n:page].abs().flatten(1).sum(1) > 0
                    ),
                },
                layer_id=layer.layer_id,
                cp_rank=self.cp_rank,
                cp_size=self.cp_size,
            )

    def materialize_full_mla_kv(
        self, forward_batch, layer: Any, k_nope: Any, k_rope: Any
    ) -> None:
        kv_lora_rank = k_nope.shape[-1]
        latent = torch.cat([k_nope, k_rope], dim=-1).contiguous()
        latent_full = self.gather_kv_cache(latent, forward_batch)
        gather_idx, _, rows = self._owned_write_rows(forward_batch)
        latent_owned = latent_full[gather_idx]
        get_kv_layers().layer(layer.layer_id).store_mla(
            layer,
            KVWriteLoc(rows, physical=True),
            latent_owned[..., :kv_lora_rank].contiguous(),
            latent_owned[..., kv_lora_rank:].contiguous(),
        )

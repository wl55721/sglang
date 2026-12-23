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

"""Interleave context parallel strategy with page-interleaved rank-local KV storage.

This is the ``--cp-kv-layout interleave-sharded-padded`` layout: the compute
geometry is plain interleave CP (each rank owns every ``cp_size``-th token
of the flattened extend batch), but each CP rank persists only its stripe
of every logical page group, so per-rank KV memory drops by roughly
``(cp_size - 1) / cp_size`` for long prefill sequences.

Only the KV write path differs from the parent strategy: the gathered
full-sequence KV is filtered to this rank's owned rows and projected to
local physical rows before the store. The read side is the attention
backend's job: it must gather the per-rank stripes back into a virtual
full-sequence view (see the Ascend FIA ``do_cp_attn_fia`` path, whose
per-row query groups this layout pairs with), so this layout is only valid
on backends that implement it, and only on PD prefill workers (a local
decode/verify read would miss ``(c-1)/c`` of every group).

The shared id-space contract and the owned-row selection live in
``layers/cp/sharded_storage.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from sglang.srt.layers.cp.base import ContextParallelStrategyKind
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.sharded_storage import owned_write_rows
from sglang.srt.layers.dcp.comm import _dcp_comm_span
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_kv_layers


class InterleaveShardedPaddedCPStrategy(InterleaveCPStrategy):
    """Interleave CP whose KV pool pages are page-interleaved across CP ranks."""

    name = "interleave-sharded-padded"
    kind = ContextParallelStrategyKind.INTERLEAVE
    cp_kv_sharded = True

    def can_apply(self, num_tokens: int, forward_batch) -> bool:
        # Unlike the parent, never fall back to a non-CP extend: with
        # rank-local storage any fallback reads missing rows. Every
        # context-parallel extend batch runs through CP; empty local shards
        # on some ranks are the backend's contract (the padding helpers and
        # the per-row attention geometry handle them).
        if self.cp_size <= 1:
            return False
        forward_mode = getattr(forward_batch, "forward_mode", None)
        if forward_mode is None or not forward_mode.is_context_parallel_extend():
            return False
        return self._prefill_backend_supports_cp()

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
        gather_idx, rows = owned_write_rows(self, forward_batch)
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

    def materialize_full_mla_kv(
        self, forward_batch, layer: Any, k_nope: Any, k_rope: Any
    ) -> Any:
        # The parent's MLA gather does not store to the pool, which under
        # rank-local storage would leave every page group missing stripes.
        # Store the owned stripes, mirroring ZigzagShardedPaddedCPStrategy,
        # and still return the gathered full-sequence view: the GPU DSA
        # prefill path consumes it as the attention's activation KV
        # (``prepare_kv_for_attention``), so the parent's return contract
        # has to hold under the sharded layout too.
        kv_lora_rank = k_nope.shape[-1]
        latent = torch.cat([k_nope, k_rope], dim=-1).contiguous()
        latent_full = self.gather_kv_cache(latent, forward_batch)
        # Layout-only write side vs the parent strategy: owned-row selection,
        # the physical-row gather out of the full view, and the pool store. A
        # device-event span so these kernels land in the breakdown instead of
        # hiding inside "attention compute".
        with _dcp_comm_span("cp_sharded_write"):
            gather_idx, rows = owned_write_rows(self, forward_batch)
            latent_owned = latent_full[gather_idx]
            get_kv_layers().layer(layer.layer_id).store_mla(
                layer,
                KVWriteLoc(rows, physical=True),
                latent_owned[..., :kv_lora_rank].contiguous(),
                latent_owned[..., kv_lora_rank:].contiguous(),
            )
        return latent_full[..., :kv_lora_rank], latent_full[..., kv_lora_rank:]

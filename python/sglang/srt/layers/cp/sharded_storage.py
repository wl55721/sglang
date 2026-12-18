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

"""Rank-local write-row selection shared by the sharded ``--cp-kv-layout`` strategies.

Id-space contract (shared with ``layers/cp/utils.py``):

* ``req_to_token`` holds VIRTUAL ids ``l * p + off`` (``l`` = 1-based virtual
  page, ``p`` = page size, ``off`` in ``[0, p)``). The forward's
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

The selection itself is storage-level and therefore strategy-agnostic: both
zigzag- and interleave-compute sharded layouts share it.
"""

from __future__ import annotations

import torch


def owned_write_rows(strategy, forward_batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The batch's owned gathered-row ids and their physical pool rows.

    Row ``i`` of the gathered full-sequence KV is logical position ``i`` of
    the extend batch. ``IterationIds.bind`` has localized ``out_cache_loc``
    into the pool's write plan: an owned row holds its physical row, any
    other row the sink (0), so ownership is ``loc > 0`` and the rows need no
    further projection (hence the caller's ``KVWriteLoc(rows, physical=True)``).
    """
    n = int(forward_batch.attn_cp_metadata.total_seq_lens)
    loc = forward_batch.out_cache_loc[:n]
    assert loc.shape[0] >= n, (
        f"{strategy.name}: out_cache_loc has {loc.shape[0]} rows < live "
        f"tokens {n}; padding must sit at the tail of out_cache_loc"
    )
    owned = loc > 0
    gather_idx = torch.nonzero(owned, as_tuple=False).squeeze(-1)
    rows = loc[gather_idx]
    return gather_idx, rows

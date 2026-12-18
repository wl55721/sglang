"""Pure-torch closed-loop simulation of the MLA/DSA sharded cp-kv-layout.

This host cannot import sglang (Windows: no ``resource`` module), so the
stripe algebra below is formula-replicated, per the verification convention
in ``cp_kv_sharded_mla_dsa_plan.md``. Every replicated formula carries its
source location:

  - ``expand_indices``    cp/utils.py ``from_cp_sharded_expanded_indices``
  - ``transfer_indices``  cp/utils.py ``get_cp_sharded_padded_cache_transfer_indices``
  - ``gather_read``       ascend_backend.py ``_cp_sharded_gather_read_mla``
                          (stripe math shared with ``_cp_sharded_gather_read``)

The write side models what ``forward_sparse`` does on NPU under a sharded
``--cp-kv-layout``: the model's CP rebuild hands forward the gathered
full-sequence latents, ``IterationIds.bind`` has localized ``out_cache_loc``
to owned physical rows (the sink 0 elsewhere), and the plain
``set_kv_buffer`` scatter therefore stores just the stripes. The read side
models ``_cp_sharded_gather_read_mla``: each rank reads its stripe pages,
the stripes are all-gathered into a scratch pool, and a rewritten block
table restores the full-sequence view with untouched call geometry.

Run: ``python sim_cp_sharded_mla_roundtrip.py``
"""

import math

import torch

torch.manual_seed(0)

TRASH = -777.0  # poison value filling unwritten pool rows


# --------------------------------------------------------------------------
# Replicated algebra (cp/utils.py)
# --------------------------------------------------------------------------
def expand_indices(value: torch.Tensor, c: int, p: int) -> torch.Tensor:
    """``from_cp_sharded_expanded_indices``: local rows -> virtual ids.

    Local group ``g`` (its ``p`` rows) expands to group ``(g-1)*c + 1..g*c``'s
    virtual ids ``l * p + off`` for ``l`` the 1-based virtual page number.
    """
    pages = value[::p] // p
    columns = torch.arange(c, device=value.device)
    offsets = torch.arange(p, device=value.device)
    return (
        ((pages[:, None, None] - 1) * c + 1 + columns[None, :, None]) * p
        + offsets[None, None, :]
    ).reshape(-1)


def transfer_indices(value: torch.Tensor, c: int, p: int) -> torch.Tensor:
    """``get_cp_sharded_padded_cache_transfer_indices``: virtual -> local.

    Virtual page ``l`` (1-based) lives on rank ``(l-1) % c`` at its local
    page ``ceil(l / c)``; non-positive values (sentinels) pass through.
    """
    shifted = value.to(torch.int64) + (c - 1) * p
    local = (shifted // (c * p)) * p + shifted % p
    return torch.where(value > 0, local, value)


# --------------------------------------------------------------------------
# Simulated sharded pool
# --------------------------------------------------------------------------
class ShardedPool:
    """One CP rank's stripe pool.

    Virtual page ``l`` (1-based, global across requests) is owned by rank
    ``(l-1) % c`` at its local page ``ceil(l / c)``. Each block is the pool's
    own paged layout ``[num_pages + 1, p, *mid, dim]`` (page 0 is the trash
    page, the sink target); ``mid=(1,)`` is the single head axis.
    """

    def __init__(self, rank: int, c: int, p: int, num_pages: int, dims, mid=(1,)):
        self.rank, self.c, self.p = rank, c, p
        self.blocks = [
            torch.full((num_pages + 1, p, *mid, dim), TRASH) for dim in dims
        ]

    def flat(self, b: int) -> torch.Tensor:
        """The block as the pool's row view ``[rows, *mid, dim]``."""
        return self.blocks[b].view(-1, *self.blocks[b].shape[2:])

    def stripe_write(self, virtual_ids: torch.Tensor, kv_blocks) -> None:
        """``set_kv_buffer`` / ``set_index_k_buffer`` semantics on localized
        ids: owned rows go to their physical row, every other row to the
        sink (page 0)."""
        loc = torch.where(
            (virtual_ids > 0)
            & (((virtual_ids // self.p) - 1) % self.c == self.rank),
            transfer_indices(virtual_ids, self.c, self.p),
            torch.zeros_like(virtual_ids),
        )
        for b, (block, values) in enumerate(zip(self.blocks, kv_blocks)):
            self.flat(b).index_copy_(0, loc, values)

    def owned_row(self, virtual_id: int) -> int:
        page = virtual_id // self.p  # 1-based virtual page
        off = virtual_id % self.p
        assert (page - 1) % self.c == self.rank, "not this rank's page"
        return ((page + self.c - 1) // self.c) * self.p + off


def build_virtual_ids(seq_lens, c: int, p: int) -> torch.Tensor:
    """The batch's virtual id table: every fresh group's rank-local rows
    expand to virtual ids (allocation.py L584-607's projection).

    Physical group ``g`` (1-based; the trash page 0 holds rows ``[0, p)``)
    owns local rows ``[g*p, (g+1)*p)``."""
    tables, next_group = [], 0
    group = c * p
    for s in seq_lens:
        g0 = next_group
        next_group = g0 + math.ceil(s / group)
        ids = []
        for g in range(g0, next_group):
            rows = torch.arange((g + 1) * p, (g + 2) * p)
            ids.append(expand_indices(rows, c, p))
        ids = torch.cat(ids) if ids else torch.zeros(0, dtype=torch.int64)
        tables.append(ids[:s])
    return torch.cat(tables) if tables else torch.zeros(0, dtype=torch.int64)


def build_block_table(seq_lens, virtual_ids, p: int, width: int) -> torch.Tensor:
    """Per-request logical page table (``forward_metadata.block_tables``):
    entry j is the request's j-th virtual page number (1-based; 0 past the
    sequence)."""
    pages = (virtual_ids // p).to(torch.int64)
    bt = torch.zeros(len(seq_lens), width, dtype=torch.int64)
    pos = 0
    for i, s in enumerate(seq_lens):
        req_pages = pages[pos : pos + s]
        for j in range(0, len(req_pages), p):
            bt[i, j // p] = req_pages[j]
        pos += s
    return bt


# --------------------------------------------------------------------------
# Replicated gather read (ascend_backend.py ``_cp_sharded_gather_read_mla``)
# --------------------------------------------------------------------------
def gather_read(pools, bt: torch.Tensor, seq_lens, c: int, p: int):
    """The stripe gather from one rank's viewpoint plus the rewritten table.

    ``all_gather_into_tensor`` concatenates the per-rank flat buffers
    rank-major, which the single-process stand-in reproduces by stacking the
    same per-rank stripe read from every pool. Blocks keep their middle
    dimensions, matching the fixed ``*b.shape[2:]`` views in
    ``_cp_sharded_gather_read_mla`` (a 2D latent slab and the pool's paged
    4D slabs, whose middle dim is the single indexer head).
    """
    bs, width = bt.shape
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int64)
    pages = (seq_lens_t + p - 1) // p
    max_slots = max(int((int(pages.max()) + c - 1) // c), 1)
    page_ids = (bt.to(torch.int64) + c - 1) // c

    per_rank = []
    for pool in pools:
        r = pool.rank
        r_cols = torch.arange(max_slots) * c + r
        r_valid = r_cols[None, :].expand(bs, -1) < pages[:, None]
        r_gather = torch.where(r_valid, r_cols[None, :].expand(bs, -1), 0)
        r_pages = torch.where(
            r_valid, page_ids.gather(1, r_gather), torch.zeros_like(page_ids[:, 0:1])
        ).expand(bs, max_slots)
        per_rank.append(
            [
                block.view(-1, p, *block.shape[2:])[r_pages.reshape(-1)]
                .view(bs, max_slots, p, *block.shape[2:])
                for block in pool.blocks
            ]
        )
    scratch = [
        torch.cat([per_rank[r][b].reshape(-1) for r in range(len(pools))], dim=0)
        .view(c * bs * max_slots, p, *per_rank[0][b].shape[3:])
        for b in range(len(pools[0].blocks))
    ]

    cols = torch.arange(width)
    rows = torch.arange(bs)
    pos = ((cols % c)[None, :] * bs + rows[:, None]) * max_slots + (cols // c)[None, :]
    new_bt = torch.where(cols[None, :] < pages[:, None], pos, torch.zeros_like(pos))
    return scratch, new_bt.to(bt.dtype)


# --------------------------------------------------------------------------
# Assertions
# --------------------------------------------------------------------------
def run_case(seq_lens, c, p, dims, tag, topk=None):
    """One closed-loop case. The pool blocks mirror the pool's own paged
    layout, ``[pages, page_size, 1, head-dim]`` (latent and index-K alike:
    the head axis is 1), and the gather keeps it through ``*shape[2:]``.
    ``topk`` runs the selection-equivalence check with that many picks."""
    mid = (1,)
    n = sum(seq_lens)
    truth = [torch.randn(n, *mid, d) for d in dims]

    # Write side: localized-id scatter (the plain set_kv_buffer /
    # set_index_k_buffer: the indexer's loc IS the batch's out_cache_loc).
    virtual_ids = build_virtual_ids(seq_lens, c, p)
    total_pages = (virtual_ids // p).max().item()
    pools = [ShardedPool(r, c, p, total_pages, dims, mid=mid) for r in range(c)]
    for pool in pools:
        pool.stripe_write(virtual_ids, truth)

    # (1) Every owned row holds the truth, bit-exactly.
    for t, v in enumerate(virtual_ids.tolist()):
        owner = (v // p - 1) % c
        for b, block_truth in enumerate(truth):
            got = pools[owner].flat(b)[pools[owner].owned_row(v)]
            assert torch.equal(got, block_truth[t]), (
                f"{tag}: write mismatch tok={t} block={b}"
            )

    # (2) No x-c replication: outside the trash page (page 0, the sink
    #     target), every row is either an owned stripe row (holding truth)
    #     or still poison; the owned sets across ranks partition the tokens.
    live_rows = 0
    for pool in pools:
        owned = {}  # physical row -> token index
        for t, v in enumerate(virtual_ids.tolist()):
            if (v // p - 1) % c == pool.rank:
                owned[pool.owned_row(v)] = t
        live_rows += len(owned)
        for b in range(len(dims)):
            flat = pool.flat(b)
            for r in range(p, flat.shape[0]):  # skip the trash page
                if r in owned:
                    assert torch.equal(flat[r], truth[b][owned[r]]), (
                        f"{tag}: rank={pool.rank} row={r} corrupted"
                    )
                else:
                    assert torch.equal(
                        flat[r], torch.full_like(flat[r], TRASH)
                    ), f"{tag}: rank={pool.rank} wrote an unowned row {r}"
    assert live_rows == n, f"{tag}: {live_rows} live rows != {n} tokens"

    # (3) Gather-read round trip: the rewritten table restores the full
    #     sequence bit-exactly for every token of every request.
    width = max(math.ceil(s / p) for s in seq_lens)
    bt = build_block_table(seq_lens, virtual_ids, p, width)
    for rank in range(c):
        scratch, new_bt = gather_read(pools, bt, seq_lens, c, p)
        for b in range(len(truth)):
            assert scratch[b].shape[1:] == (p, *mid, dims[b]), (
                f"{tag}: gather lost the block middle dims: {scratch[b].shape}"
            )
        pos = 0
        for i, s in enumerate(seq_lens):
            for t in range(s):
                row = int(new_bt[i, t // p])
                for b in range(len(truth)):
                    assert torch.equal(scratch[b][row, t % p], truth[b][pos + t]), (
                        f"{tag}: read mismatch rank={rank} req={i} tok={t} "
                        f"block={b}"
                    )
            pos += s
        # (4) Slots past a sequence must stay pinned to scratch row 0 (the
        #     trash convention the dense path relies on for null entries).
        pages = torch.tensor([math.ceil(s / p) for s in seq_lens], dtype=torch.int64)
        cols = torch.arange(width)
        empty = cols[None, :] >= pages[:, None]
        if empty.any():
            assert (new_bt[empty] == 0).all(), f"{tag}: empty slot off scratch 0"

        # (6) Selection equivalence: a deterministic top-k over the rebuilt
        #     view must pick the same logical positions as one over the
        #     non-sharded full pool (the indexer's bit-exactness contract).
        if topk:
            queries = torch.randn(n, *mid, dims[0])
            scores_dense = (truth[0][:n] * queries).sum(
                dim=tuple(range(1, queries.dim()))
            )
            pos = 0
            for i, s in enumerate(seq_lens):
                dense_pick = (
                    torch.topk(scores_dense[pos : pos + s], min(topk, s)).indices
                    + pos
                )
                rebuilt = torch.stack(
                    [
                        scratch[0][int(new_bt[i, t // p]), t % p]
                        for t in range(s)
                    ]
                )
                scores_view = (rebuilt * queries[pos : pos + s]).sum(
                    dim=tuple(range(1, queries.dim()))
                )
                view_pick = (
                    torch.topk(scores_view, min(topk, s)).indices + pos
                )
                assert torch.equal(dense_pick, view_pick), (
                    f"{tag}: top-k drift rank={rank} req={i}"
                )
                pos += s

    # (5) The transfer projection is the write's inverse for owned pages.
    for v in virtual_ids.tolist():
        owner = (v // p - 1) % c
        proj = transfer_indices(torch.tensor([v], dtype=torch.int64), c, p).item()
        assert proj == pools[owner].owned_row(v), f"{tag}: projection mismatch"

    print(f"  PASS {tag}: c={c} p={p} seq={seq_lens} dims={dims} mid={mid}")


def _cases():
    for c, p in [(2, 4), (3, 4), (4, 8)]:
        yield ([c * p * 2], c, p, [576])
    yield ([7, 1], 2, 4, [576, 64])  # ragged tails, two blocks (bf16 MLA)
    for c, p in [(2, 4), (3, 4), (4, 8)]:
        yield ([c * p + p // 2, 1], c, p, [576, 64])
    for c, p in [(2, 4), (4, 8), (2, 128)]:
        yield ([17, 3, c * p], c, p, [528])  # single packed block (store-fp8 MLA)


def _indexer_cases():
    # The NPU indexer slab shares the pool's paged [pages, page_size, 1,
    # head_dim] layout for index-K (kpool=1: index_page_size == page_size);
    # the top-k check asserts selection equivalence against the full pool.
    for c, p in [(2, 4), (3, 4), (4, 8), (2, 128)]:
        yield ([17, 3, c * p], c, p, [128], 8)
    # The quantized indexer's per-row scale slab: same paged layout, dim 1.
    for c, p in [(2, 4), (4, 8)]:
        yield ([17, 3, c * p], c, p, [1], None)


def main():
    for seq_lens, c, p, dims in _cases():
        run_case(seq_lens, c, p, dims, "latent")
    for seq_lens, c, p, dims, topk in _indexer_cases():
        tag = "indexer-scale" if dims == [1] else "indexer"
        run_case(seq_lens, c, p, dims, tag, topk=topk)
    print("ALL PASS")


if __name__ == "__main__":
    main()

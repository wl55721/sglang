"""Pure-torch closed-loop simulation of the sharded cp-kv-layout x DSA index-kpool composite.

This host cannot import sglang (Windows: no ``resource`` module), so every
formula is replicated with its source location, per the verification
convention in ``cp_kv_sharded_mla_dsa_plan.md``.

Geometry under test (the composite algebra):

* NPU DSA kpool forces the allocator page to ``128 * kpool`` tokens
  (arg_groups/model_overrides/deepseek_v2.py L235-244, ``dcp_size > 1``
  rejected) while the backend divides its own page back to 128
  (hardware_backend/npu/attention/ascend_dsa_backend.py L122-130), so the
  index buffer page is ``page_size // index_kpool = 128`` slots
  (memory_pool_npu.py L922-924) and one buffer page == one allocator page ==
  kpool 128-token rows == 128 pools.
* The CP stripe unit is the allocator's virtual page
  (layers/cp/sharded_storage.py L19-31: virtual page ``l`` (1-based) -> rank
  ``(l-1) % c`` at local ``ceil(l / c)``; page-table column ``j`` -> rank
  ``j % c`` at that rank's ``j // c``-th owned slot). Because the stripe unit
  *is* the pooled page, pool ``p`` belongs to exactly one rank --
  ``(p // SPP) % c`` -- at local page ``(p // SPP) // c``, slot ``p % SPP``:
  no intra-page slot-run mixing, and the kpool=1 page algebra lifts verbatim
  to 128-pool pages.

Replicated formulas:

  - compress    sgl-kernel-npu torch_native
                kpool_decode_update_and_maybe_write_cache.py L53-83:
                ``probs = exp(score + ape - max)``;
                ``compressed = sum(keys * probs) / sum(probs)``
  - write plan  sglang layers/attention/dsa/kpool_plan.py
                ``_kpool_plan_to_npu`` L343-353 (``pool_page_group`` /
                ``token_page_row`` / ``packed_page // kpool`` /
                ``packed * index_page_size + pool_id % index_page_size``),
                evaluated on the rank's LOCAL page table under the sharded
                layout
  - page tables ascend_dsa_backend.py L335-340 (``token_table[:, ::128] // 128``)
                and L347-356 (``pool_page_table = real[:, ::kpool] // kpool``)
  - gather      ascend_backend.py ``_cp_sharded_gather_read_mla`` rank-major
                interleave (``pos = (col % c * bs + row) * max_slots + col // c``),
                as in sim_cp_sharded_mla_roundtrip.py ``gather_read``
  - consumer    sgl-kernel-npu torch_native pool_key_indexer.py
                ``_scores`` L30-45, ``_select`` L48-78, ``_paged_pool_keys``
                L81-88 (TND queries / PA_BBND pooled keys, mask_mode=3)

Out of scope (assumed or noted): the token-level CP gather (proven by
sim_cp_sharded_mla_roundtrip.py), decode-path kpool writes (tail ring),
FP8/INT8 index buffers, hybrid-linear pools (NPUDSATokenToKVPool asserts
``index_kpool == 1``), chunked prefill beyond one chunk.

Run: ``python sim_cp_sharded_kpool_roundtrip.py``
"""

import torch

P_PAGE = 128  # tokens per physical 128-token row == index slots per buffer page
SPP = P_PAGE  # index_page_size = (128 * kpool) // kpool == 128 for any kpool
TRASH = -777.0  # poison value for slots no closed pool ever occupies


# --------------------------------------------------------------------------
# Replicated pool compression (kpool_decode_update_and_maybe_write_cache.py
# L53-83, fp32 reference semantics)
# --------------------------------------------------------------------------
def compress_pool(keys: torch.Tensor, scores: torch.Tensor, ape: torch.Tensor) -> torch.Tensor:
    """One closed pool's pooled vector: keys [kpool, D], scores [kpool],
    ape [kpool, D] -> [D]."""
    stacked = scores.unsqueeze(-1).float() + ape.float()
    probs = torch.exp(stacked - stacked.max(dim=0, keepdim=True).values)
    return (keys.float() * probs).sum(dim=0) / probs.sum(dim=0)


# --------------------------------------------------------------------------
# Replicated consumer (pool_key_indexer.py, TND / PA_BBND, mask_mode=3)
# --------------------------------------------------------------------------
def _paged_pool_keys(pool_key, block_table, request, pool_count):
    blocks = block_table[request].to(torch.long)
    pages = pool_key.index_select(0, blocks).flatten(0, 1)
    if pool_count > pages.shape[0]:
        raise ValueError("actual_seq_k exceeds paged pool_key capacity")
    return pages[:pool_count]


def _scores(query, pool_key, weights, *, mask_mode):
    head_dim = query.shape[-1]
    score = torch.einsum("qhd,kd->qhk", query.float(), pool_key[:, 0].float())
    score.mul_(head_dim**-0.5).relu_()
    score.mul_(weights.float().unsqueeze(-1))
    score = score.sum(dim=1)
    if mask_mode == 0:
        return score
    if mask_mode != 3:
        raise NotImplementedError("torch_native supports mask_mode 0 or 3 only")
    query_length, pool_count = score.shape
    query_pos = torch.arange(query_length, device=score.device).unsqueeze(-1)
    pool_pos = torch.arange(pool_count, device=score.device)
    visible = pool_pos <= query_pos + pool_count - query_length
    return score.masked_fill(~visible, -torch.inf)


def _select(score, *, topk, pool_size, pool_tail_k):
    query_length, pool_count = score.shape
    selected_pools = topk // pool_size
    result = torch.full((query_length, topk + pool_size - 1), -1, dtype=torch.int32)
    width = min(selected_pools, pool_count)
    if width:
        values, pools = score.topk(width, dim=-1)
        token_offsets = torch.arange(pool_size)
        expanded = pools.unsqueeze(-1) * pool_size + token_offsets
        expanded = expanded.masked_fill(values.unsqueeze(-1).isneginf(), -1)
        result[:, : width * pool_size] = expanded.reshape(query_length, -1).to(
            torch.int32
        )
    if not 0 <= pool_tail_k < pool_size:
        raise ValueError("pool_tail_k must be in [0, pool_size)")
    if pool_tail_k:
        tail = pool_count * pool_size + torch.arange(pool_tail_k)
        result[:, topk : topk + pool_tail_k] = tail.to(torch.int32)
    return result


def consumer_indices(view, bt, spans, queries, weights, topk, kpool):
    """pool_key_indexer.py TND/PA_BBND branch (L150-190): ``view`` is the
    paged buffer ``[pages, SPP, 1, D]``, ``bt`` the pooled page table."""
    out = []
    q0 = 0
    for req, s in enumerate(spans):
        keys = _paged_pool_keys(view, bt, req, s["pool_count"])
        q1 = q0 + s["q_len"]
        score = _scores(queries[q0:q1], keys, weights[q0:q1], mask_mode=3)
        out.append(_select(score, topk=topk, pool_size=kpool,
                           pool_tail_k=s["pool_tail_k"]))
        q0 = q1
    return torch.cat(out)


# --------------------------------------------------------------------------
# Case runner
# --------------------------------------------------------------------------
def run_case(c, kpool, seq_lens, dim, tag, q_per=3, topk_pools=8, seed=0):
    torch.manual_seed(seed)
    bs = len(seq_lens)
    ape = torch.randn(kpool, dim)
    keys = [torch.randn(s, dim) for s in seq_lens]
    scores = [torch.randn(s) for s in seq_lens]

    # ---- dense truth: the non-sharded buffer the algebra must restore -----
    truth = []
    for i, s in enumerate(seq_lens):
        n_pools = s // kpool
        pool_tail_k = s % kpool
        # pooled-table width == ceil(pool_seq_len / index_page_size)
        # (production _append_local_rows); <= the allocator page count.
        ppages = -(-n_pools // SPP)
        tpages = -(-s // (kpool * P_PAGE))  # allocator pages (deepseek_v2.py L240)
        pooled = (
            torch.stack(
                [
                    compress_pool(keys[i][p * kpool:(p + 1) * kpool],
                                  scores[i][p * kpool:(p + 1) * kpool], ape)
                    for p in range(n_pools)
                ]
            )
            if n_pools
            else torch.zeros(0, dim)
        )
        G = torch.full((ppages, SPP, 1, dim), TRASH)
        if n_pools:
            G.view(-1, 1, dim)[:n_pools] = pooled.unsqueeze(1)
        assert tpages >= ppages, f"{tag}: page hierarchy broken"
        truth.append(dict(L=s, n_pools=n_pools, pool_tail_k=pool_tail_k,
                          ppages=ppages, tpages=tpages, pooled=pooled, G=G))

    def pages_r(i, r):
        p = truth[i]["ppages"]
        return -(-(p - r) // c) if r < p else 0

    # ---- sharded write: closed-form rank-local plan ------------------------
    # pool p -> virtual page j = p // SPP -> rank j % c at local page j // c,
    # slot p % SPP (stripe unit == pooled page, sharded_storage.py L19-31).
    local = [
        [torch.full((pages_r(i, r), SPP, 1, dim), TRASH) for i in range(bs)]
        for r in range(c)
    ]
    for i, t in enumerate(truth):
        n = t["n_pools"]
        if not n:
            continue
        p = torch.arange(n)
        j = torch.div(p, SPP, rounding_mode="floor")
        loc = torch.div(j, c, rounding_mode="floor") * SPP + p % SPP
        for r in range(c):
            sel = (j % c) == r
            if sel.any():
                local[r][i].view(-1, 1, dim).index_copy_(
                    0, loc[sel], t["pooled"][sel].unsqueeze(1)
                )

    # ---- (A3) brute-force write: independent per-page loop ------------------
    brute = [
        [torch.full((pages_r(i, r), SPP, 1, dim), TRASH) for i in range(bs)]
        for r in range(c)
    ]
    for i, t in enumerate(truth):
        for j in range(t["ppages"]):
            r, g = j % c, j // c
            for slot in range(SPP):
                pidx = j * SPP + slot
                if pidx < t["n_pools"]:
                    brute[r][i][g, slot, 0] = t["pooled"][pidx]
    for r in range(c):
        for i in range(bs):
            assert torch.equal(local[r][i], brute[r][i]), (
                f"{tag}: closed-form plan != brute force (rank {r} req {i})"
            )

    # ---- (A1) owned slots hold the rank's recomputed pool, bit-exactly -----
    for i, t in enumerate(truth):
        for pidx in range(t["n_pools"]):
            j, slot = divmod(pidx, SPP)
            r, g = j % c, j // c
            recomputed = compress_pool(
                keys[i][pidx * kpool:(pidx + 1) * kpool],
                scores[i][pidx * kpool:(pidx + 1) * kpool], ape,
            )
            assert torch.equal(recomputed, t["pooled"][pidx]), (
                f"{tag}: rank's recomputed pool {pidx} != dense truth"
            )
            assert torch.equal(local[r][i][g, slot, 0], recomputed), (
                f"{tag}: pool {pidx} mismatch on rank {r}"
            )

    # ---- (A2) trash discipline, single ownership, buffer economy -----------
    for i, t in enumerate(truth):
        n, ppages = t["n_pools"], t["ppages"]
        if n:
            p = torch.arange(n)
            j = torch.div(p, SPP, rounding_mode="floor")
            loc = torch.div(j, c, rounding_mode="floor") * SPP + p % SPP
        total_owned = 0
        for r in range(c):
            pr = pages_r(i, r)
            owned_mask = torch.zeros(pr * SPP, dtype=torch.bool)
            if n:
                sel = (j % c) == r
                owned_mask[loc[sel]] = True
                total_owned += int(sel.sum())
            flat = local[r][i].view(-1, 1, dim)
            assert bool((flat[~owned_mask] == TRASH).all()), (
                f"{tag}: rank {r} wrote an unowned slot (req {i})"
            )
        assert total_owned == n, f"{tag}: {total_owned} owned slots != {n} pools"
        assert sum(pages_r(i, r) for r in range(c)) == ppages, (
            f"{tag}: local page economy broken (req {i})"
        )

    # ---- (A4) page-table tricks --------------------------------------------
    # Dense-path baseline: with the identity (pre-bind) table of
    # ascend_dsa_backend.py L335-340, real[j*kpool] // kpool == j -- the
    # kpool_plan.py L343-353 row-number trick returns the virtual page id.
    # Sharded: the rank's LOCAL table (dense over its kpool-row runs, whose
    # reservation is guaranteed by the 128*kpool allocator page) turns
    # local_real[group_row] // kpool into the local page id == the direct
    # projection (j - r) // c. An allocator that does not reserve kpool-row
    # runs breaks the trick while the projection survives.
    max_tpages = max(t["tpages"] for t in truth)
    global_real = torch.arange(max_tpages * kpool)
    for i, t in enumerate(truth):
        n = t["n_pools"]
        if not n:
            continue
        p = torch.arange(n)
        j = torch.div(p, SPP, rounding_mode="floor")
        packed_g = global_real[j * kpool] // kpool
        assert torch.equal(packed_g, j), f"{tag}: global row-number trick broken"
        for r in range(c):
            sel = (j % c) == r
            if not sel.any():
                continue
            local_rows = torch.div(j[sel] - r, c, rounding_mode="floor") * kpool
            max_rows = pages_r(i, r) * kpool
            local_real = torch.arange(max_rows)
            packed_l = local_real[local_rows] // kpool
            assert torch.equal(packed_l, torch.div(j[sel], c, rounding_mode="floor")), (
                f"{tag}: local row-number trick mismatch (rank {r} req {i})"
            )
            packed_bad = (local_real + kpool)[local_rows] // kpool
            assert not torch.equal(
                packed_bad, torch.div(j[sel], c, rounding_mode="floor")
            ), f"{tag}: trick should diverge on an unaligned local base"

    # ---- (A5) rank-major gather + rewritten pooled table --------------------
    width = max(t["ppages"] for t in truth)
    max_slots = max(-(-t["ppages"] // c) for t in truth)
    max_slots = max(max_slots, 1)
    scratch = torch.full((c * bs * max_slots, SPP, 1, dim), TRASH)
    for r in range(c):
        for i in range(bs):
            pr = pages_r(i, r)
            if pr:
                base = (r * bs + i) * max_slots
                scratch[base:base + pr] = local[r][i]

    cols = torch.arange(width)
    rows = torch.arange(bs)
    new_bt = ((cols % c)[None, :] * bs + rows[:, None]) * max_slots + (cols // c)[None, :]
    pages_t = torch.tensor([t["ppages"] for t in truth], dtype=torch.int64)
    new_bt = torch.where(cols[None, :] < pages_t[:, None], new_bt,
                         torch.zeros_like(new_bt))

    for i, t in enumerate(truth):
        for jj in range(t["ppages"]):
            assert int(new_bt[i, jj]) == (
                (jj % c) * bs + i
            ) * max_slots + jj // c, f"{tag}: table interleave mismatch"
            row = int(new_bt[i, jj])
            assert torch.equal(scratch[row], t["G"][jj]), (
                f"{tag}: reconstructed page {jj} of req {i} != dense truth "
                "(whole 128-slot page, dead slots included)"
            )
        dead = torch.arange(width) >= t["ppages"]
        if dead.any():
            assert bool((new_bt[i][dead] == 0).all()), (
                f"{tag}: dead table entry not pinned to scratch 0"
            )

    # ---- (A6) consumer equivalence: truth view vs reconstruction ------------
    spans, q_lens = [], []
    for t in truth:
        ql = min(q_per, t["L"])
        q_lens.append(ql)
        spans.append(dict(pool_count=t["n_pools"], pool_tail_k=t["pool_tail_k"],
                          q_len=ql))
    total_q = sum(q_lens)
    queries = torch.randn(total_q, 1, dim)
    weights = torch.randn(total_q, 1)
    topk = topk_pools * kpool

    offsets = [0]
    for t in truth:
        offsets.append(offsets[-1] + t["ppages"])
    view_t = torch.cat([t["G"] for t in truth], dim=0)
    bt_t = torch.zeros(bs, width, dtype=torch.int64)
    for i, t in enumerate(truth):
        for jj in range(t["ppages"]):
            bt_t[i, jj] = offsets[i] + jj

    res_t = consumer_indices(view_t, bt_t, spans, queries, weights, topk, kpool)
    res_s = consumer_indices(scratch, new_bt, spans, queries, weights, topk, kpool)
    assert torch.equal(res_t, res_s), (
        f"{tag}: consumer drift between truth view and reconstruction"
    )

    # ---- (A7) tail semantics, fill discipline, mask shape -------------------
    q0 = 0
    for req, (t, ql) in enumerate(zip(truth, q_lens)):
        n, tail_k = t["n_pools"], t["pool_tail_k"]
        assert tail_k == t["L"] % kpool, f"{tag}: pool_tail_k definition"
        block = res_t[q0:q0 + ql]
        if tail_k:
            expect = (n * kpool + torch.arange(tail_k)).to(torch.int32)
            assert torch.equal(block[:, topk:topk + tail_k], expect.expand(ql, -1)), (
                f"{tag}: tail token positions req {req}"
            )
        width_sel = min(topk_pools, n)
        if width_sel * kpool < topk:
            assert bool((block[:, width_sel * kpool:topk] == -1).all()), (
                f"{tag}: unpicked topk lanes not -1 (req {req})"
            )
        # topk lanes hold global TOKEN positions (pool * kpool + offset),
        # so reduce to pools before checking the right-aligned mask:
        # row 0 may only pick pools < n - ql + 1.
        picks = block[0, :topk]
        pick_pools = torch.div(picks, kpool, rounding_mode="floor")
        assert bool(((picks == -1) | (pick_pools < n - ql + 1)).all()), (
            f"{tag}: row-0 picks violate the right-aligned mask (req {req})"
        )
        if n == 0:  # L < kpool: zero pools, every token is tail
            expect = torch.arange(t["L"]).to(torch.int32)
            assert torch.equal(block[:, topk:topk + t["L"]], expect.expand(ql, -1)), (
                f"{tag}: all-tail request {req}"
            )
        q0 += ql

    print(f"  PASS {tag}: c={c} kpool={kpool} seq={seq_lens} dim={dim}")


def _cases():
    yield (2, 1, [700], "kpool1-sanity", 0)
    yield (2, 2, [600, 3, 1], "batch-mixed-tails", 1)
    yield (3, 2, [600], "kpool-lt-c", 2)
    yield (4, 4, [1024, 700], "kpool-eq-c", 3)
    yield (3, 4, [513], "dead-token-page", 4)
    yield (2, 4, [257], "ragged-single-page", 5)
    yield (4, 2, [600, 17], "kpool-lt-c-multi", 6)
    yield (2, 4, [1023], "kpool-gt-c", 7)
    yield (3, 2, [600, 17, 2], "batch-kpool2", 8)


def main():
    for idx, (c, kpool, seq_lens, tag, _) in enumerate(_cases()):
        run_case(c, kpool, seq_lens, 8, tag, seed=1000 + idx)
    print("ALL PASS")


if __name__ == "__main__":
    main()

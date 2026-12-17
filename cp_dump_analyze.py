"""Offline analyzer for SGLANG_DEBUG_CP_DUMP snapshots.

Run this on the machine that produced the dumps (needs only torch):

    python cp_dump_analyze.py /tmp/sglang_cp_dump

It reads every ``.pt`` snapshot written by the SGLANG_DEBUG_CP_DUMP
instrumentation, runs the round self-checks (pool readback vs write
source) and the cross-round comparison (default vs zigzag-sharded-padded
layout), and prints a text verdict. Nothing needs to leave the machine.

Interpretation table reproduced here for reference:
  - sharded self-check mismatch  -> scatter/pool-write bug
  - default self-check mismatch  -> even the baseline store path is broken
  - fia q mismatch               -> inputs differ, not a KV bug
  - fia metadata mismatch        -> FIA metadata (cu_seqlens / cache_seqlens)
  - fia attn_out mismatch while everything else matches -> P-side KV
    semantics differ; bug is upstream of attention output
  - write-audit ownership/projection violations -> the write-side id
    projection contradicts the runtime truth (transfer/allocator bug)
  - write-audit cross-rank duplicates -> two ranks stored the same virtual
    page (SPMD allocation broken)
  - page-norm near-zero stripe -> part of the sharded scratch never got
    written (missing all_gather contribution)
  - scratch-mapping mismatch -> the read-side gather built a wrong scratch
  - scratch-mapping all-match -> FIA consumes identical KV, so the bug is
    in FIA's handling of the new block_table metadata
  - everything matches           -> corruption happens further downstream
"""

import glob
import os
import sys

import torch

ATOL = 1e-2
RTOL = 1e-2


def infer_page_size(dumps):
    """The FIA kv_k rows are pages: [pages, page_size, ...]."""
    for _, d in dumps:
        t = d.get("kv_k")
        if torch.is_tensor(t) and t.dim() >= 3:
            return int(t.shape[1])
    return None


def expected_physical(virtual_loc, p, c):
    """Independently derived virtual->local-physical projection:
    virtual page l lives at 1-based local page ceil(l / c), same offset."""
    v = virtual_loc.to(torch.int64)
    return ((v // p + c - 1) // c) * p + v % p


def stats(t):
    f = t.float()
    return {
        "shape": tuple(t.shape),
        "dtype": str(t.dtype),
        "mean": f.mean().item(),
        "absmax": f.abs().max().item(),
        "norm": f.norm().item(),
    }


def diff(a, b):
    """Return (max_abs_diff, num_mismatch); None num_mismatch = shape mismatch."""
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return (0.0, 0) if a == b else (float("inf"), 1)
    if a.shape != b.shape:
        return ("shape %s vs %s" % (tuple(a.shape), tuple(b.shape)), None)
    if a.numel() == 0:
        return (0.0, 0)
    fa, fb = a.float(), b.float()
    d = (fa - fb).abs()
    tol = ATOL + RTOL * fb.abs()
    return (d.max().item(), int((d > tol).sum().item()))


def fmt_pair(a, b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return "EQUAL (%s)" % (a,) if a == b else "DIFFER: %s vs %s" % (a, b)
    r = diff(a, b)
    if r[1] is None:
        return "SHAPE MISMATCH %s" % r[0]
    return "max_abs_diff=%.3e mismatch=%d/%d" % (r[0], r[1], a.numel())


def load_dumps(directory):
    dumps = []
    for path in sorted(glob.glob(os.path.join(directory, "*.pt"))):
        try:
            dumps.append((os.path.basename(path), torch.load(path, map_location="cpu")))
        except Exception as exc:  # noqa: BLE001
            print("!! failed to load %s: %s" % (path, exc))
    return dumps


def self_check(name, d):
    """Pool readback vs write source for one round dump."""
    print("== self-check [%s] (pid %s, cp_rank %s/%s, %s tokens)"
          % (name, d.get("pid"), d.get("cp_rank"), d.get("cp_size"), d.get("num_tokens")))
    for src, pool in (("kv_src_k", "pool_k"), ("kv_src_v", "pool_v")):
        if src in d and pool in d:
            p = d[pool]
            # The FIA pool view is [rows, 1, H, D]; drop the head dim.
            if torch.is_tensor(p) and p.dim() == 4 and p.shape[1] == 1:
                p = p.squeeze(1)
            print("   %-9s vs %-9s : %s" % (src, pool, fmt_pair(d[src], p)))
        else:
            print("   %-9s/%-9s missing, skipped" % (src, pool))


def cross_round(a, b):
    """Compare the default-round dump against the sharded-round dump."""
    print("== cross-round [default pid %s] vs [sharded pid %s]"
          % (a.get("pid"), b.get("pid")))
    for key in ("q", "attn_out"):
        if key in a and key in b:
            print("   %-12s: %s" % (key, fmt_pair(a[key], b[key])))
        else:
            print("   %-12s: missing in one round, skipped" % key)
    print("   -- FIA metadata (must match between rounds) --")
    for key in ("cu_seqlens_q", "cache_seqlens_kv", "max_seqlen_q"):
        if key in a and key in b:
            print("   %-16s: %s" % (key, fmt_pair(a[key], b[key])))
        else:
            print("   %-16s: missing, skipped" % key)
    if "block_table" in a and "block_table" in b:
        print("   %-16s: %s (page allocation order may legitimately differ)"
              % ("block_table", fmt_pair(a["block_table"], b["block_table"])))
        print("   default block_table rows:\n%s" % a["block_table"])
        print("   sharded block_table rows:\n%s" % b["block_table"])
        pbt = b.get("pool_bt")
        if torch.is_tensor(pbt):
            print("   sharded pool-side bt (the scratch read's input):\n%s" % pbt)
    else:
        print("   %-16s: missing, skipped" % "block_table")
    print("   -- raw paged cache rows (physical layouts differ by design; "
          "equality is informational only) --")
    for key in ("kv_k", "kv_v"):
        if key in a and key in b:
            sa, sb = stats(a[key]), stats(b[key])
            print("   %-6s default norm=%.4e absmax=%.4e | sharded norm=%.4e absmax=%.4e"
                  % (key, sa["norm"], sa["absmax"], sb["norm"], sb["absmax"]))
        else:
            print("   %-6s: missing, skipped" % key)
    if "attn_out" in a and "attn_out" in b and torch.is_tensor(a["attn_out"]):
        fa = a["attn_out"].float()
        fb = b["attn_out"].float()
        if fa.shape == fb.shape and fa.dim() >= 2:
            d = (fa - fb).abs().amax(dim=tuple(range(1, fa.dim())))
            tol = ATOL + RTOL * fb.abs().amax(dim=tuple(range(1, fb.dim())))
            bad = (d > tol).nonzero().flatten().tolist()
            print("   -- attn_out per-row mismatch: %d/%d rows differ" % (len(bad), fa.shape[0]))
            print("   differing rows: %s" % bad)


def kv_src_align(default, sharded):
    """Compare the gathered write sources of both rounds, aligned on the
    virtual row each row holds. Virtual rows are layout-independent, so
    any mismatch means the gathered KV itself is wrong (all_gather /
    reorder), not the pool scatter (already proven by the self-checks)."""
    print("== write-source alignment [default pid %s rank %s] vs "
          "[sharded pid %s rank %s]"
          % (default.get("pid"), default.get("cp_rank"),
             sharded.get("pid"), sharded.get("cp_rank")))
    for key in ("virtual_loc", "kv_src_k", "kv_src_v"):
        if key not in default or key not in sharded:
            print("   %s missing in one dump, skipped" % key)
            return
    dmap = {int(v): i for i, v in enumerate(default["virtual_loc"].tolist())}
    matched = [i for i, v in enumerate(sharded["virtual_loc"].tolist())
               if int(v) in dmap]
    print("   rows matched on virtual_loc: %d/%d (dump covers disjoint "
          "page ranges; a partial match is expected)" % (len(matched),
                                                         sharded["virtual_loc"].shape[0]))
    if not matched:
        print("   no overlap; raise SGLANG_DEBUG_CP_DUMP_ROWS and rerun")
        return
    di = torch.tensor([dmap[int(sharded["virtual_loc"][i])] for i in matched])
    si = torch.tensor(matched)
    print("   kv_src_k: %s" % fmt_pair(default["kv_src_k"][di], sharded["kv_src_k"][si]))
    print("   kv_src_v: %s" % fmt_pair(default["kv_src_v"][di], sharded["kv_src_v"][si]))


def write_audit(write_list, p, c):
    """Validate the write dumps against the SPMD contract using their
    runtime ground truth (logical_idx / virtual_loc / physical_rows).

    Contract (zigzag_sharded.py header): virtual id = l*p+off with a
    1-based virtual page l; page l belongs to rank (l-1) % c and lives at
    physical row ceil(l/c)*p + off. These numbers are what actually ran,
    so violations are real even if static derivation disagrees.
    """
    if p is None or not write_list:
        print("== write-audit: skipped (page size unknown or no dumps)")
        return
    have = []
    for fname, d in write_list:
        vl = d.get("virtual_loc")
        pr = d.get("physical_rows")
        if not torch.is_tensor(vl) or not torch.is_tensor(pr):
            print("== write-audit [%s]: virtual_loc/physical_rows missing, skipped" % fname)
            continue
        have.append((int(d.get("cp_rank") or 0), d))
        print("== write-audit [%s] (pid %s, cp_rank %s/%s, %d rows)"
              % (fname, d.get("pid"), d.get("cp_rank"), d.get("cp_size"),
                 vl.shape[0]))
        exp = expected_physical(vl, p, c)
        n = vl.shape[0]
        li = d.get("logical_idx")
        print("   row | logical | virtual(page,off) | physical | expected")
        for i in range(min(4, n)):
            v = int(vl[i])
            print("   %3d | %7s | %6d(%3d,%3d) | %8d | %8d"
                  % (i,
                     int(li[i]) if torch.is_tensor(li) else -1,
                     v // p, v % p, v,
                     int(pr[i]), int(exp[i])))
        l = vl.to(torch.int64) // p
        own_bad = int(((l - 1) % c != int(d.get("cp_rank") or 0)).sum().item())
        proj_bad = int((exp != pr.to(torch.int64)).sum().item())
        print("   ownership violations: %d/%d rows ((page-1)%%c != rank)"
              % (own_bad, n))
        print("   projection violations: %d/%d rows (ceil(page/c)*p+off != physical_rows)"
              % (proj_bad, n))
        if torch.is_tensor(li) and li.numel():
            print("   logical_idx range: [%d, %d]" % (int(li.min()), int(li.max())))
        lp = d.get("loc_pages")
        if torch.is_tensor(lp) and lp.numel():
            print("   loc_pages (write plan): %s" % lp.tolist())
        vp = d.get("virtual_pages")
        if torch.is_tensor(vp) and vp.numel():
            print("   virtual_pages (SPMD mirror): %s" % vp.tolist())
        nz = d.get("src_pages_nz")
        if torch.is_tensor(nz) and nz.numel():
            zero_at = (~nz).nonzero().flatten().tolist()
            print("   src_pages_nz: %d/%d pages non-zero; zero pages: %s"
                  % (int(nz.sum()), nz.numel(), zero_at[:24]))
    if len(have) >= 2:
        print("   -- cross-rank SPMD --")
        union = torch.cat([d["virtual_loc"].to(torch.int64) for _, d in have])
        dup = union.numel() - int(torch.unique(union).numel())
        print("   virtual_loc duplicates across ranks: %d (must be 0)" % dup)
        mirrors = [d.get("virtual_pages") for _, d in have]
        if all(torch.is_tensor(m) and m.numel() for m in mirrors):
            same = all(torch.equal(mirrors[0], m) for m in mirrors[1:])
            print("   virtual_pages identical across ranks: %s (must be True)" % same)


def page_norm_table(fia, label):
    """Per-page norm of the FIA-visible KV rows (each row is one page).

    A stripe of near-zero pages in the sharded scratch shows exactly which
    rank's pool pages never landed, which explains a sharded/default global
    norm ratio near 0.5."""
    if fia is None:
        return
    print("== page-norm [%s]" % label)
    for key in ("kv_k", "kv_v"):
        t = fia.get(key)
        if not torch.is_tensor(t) or t.dim() < 2:
            print("   %s: missing, skipped" % key)
            continue
        norms = t.float().flatten(1).norm(dim=1)
        zero_mask = norms < 1e-6
        zero = int(zero_mask.sum().item())
        print("   %s: %d pages, %d near-zero" % (key, norms.numel(), zero))
        if zero:
            print("   %s: near-zero pages: %s"
                  % (key, zero_mask.nonzero().flatten().tolist()))
        print("   %s: first-8 norms: %s"
              % (key, ", ".join("%.3e" % x for x in norms[:8].tolist())))


def scratch_mapping_check(fia_def, fia_shd, c):
    """Decisive read-side test: for logical column j the sharded round hands
    FIA scratch page new_bt[j] while the default round hands pool page
    bt[j]; both pages must hold the same logical page token-for-token.

    All-match      -> the KV FIA consumes is identical; the bug is in FIA's
                      consumption of the new metadata.
    Any mismatch   -> the read-side gather built a wrong scratch; the
                      page-norm table above characterizes the pattern."""
    if fia_def is None or fia_shd is None:
        return
    bt0 = fia_def.get("block_table")
    nbt = fia_shd.get("block_table")
    if not torch.is_tensor(bt0) or not torch.is_tensor(nbt):
        print("== scratch-mapping: skipped (block_table missing)")
        return
    print("== scratch-mapping (logical column j: default pool page bt[j] "
          "vs scratch page new_bt[j])")
    cols = min(bt0.shape[-1], nbt.shape[-1])
    dp = bt0.reshape(-1)[:cols].to(torch.int64)
    sp = nbt.reshape(-1)[:cols].to(torch.int64)
    if c:
        max_slots = nbt.shape[-1] // c
        pred = (torch.arange(cols) % c) * max_slots + torch.arange(cols) // c
        bad = int((pred.to(torch.int64) != sp).sum().item())
        print("   new_bt structure: %d/%d columns off the (j%%c)*%d+j//c formula"
              % (bad, cols, max_slots))
    dk, dv = fia_def.get("kv_k"), fia_def.get("kv_v")
    nk, nv = fia_shd.get("kv_k"), fia_shd.get("kv_v")
    if (not torch.is_tensor(dk) or not torch.is_tensor(nk)
            or dk.dim() < 3 or nk.dim() < 3):
        print("   kv_k missing or not paged; skipped")
        return
    valid = (dp >= 0) & (dp < dk.shape[0]) & (sp >= 0) & (sp < nk.shape[0])
    print("   comparable columns: %d/%d (out-of-range masked)"
          % (int(valid.sum().item()), cols))
    for name, a_all, b_all in (("k", dk, nk), ("v", dv, nv)):
        if not torch.is_tensor(a_all) or not torch.is_tensor(b_all):
            print("   %s: missing, skipped" % name)
            continue
        if not bool(valid.any()):
            print("   %s: no comparable columns" % name)
            continue
        a = a_all[dp[valid]].float().flatten(1)
        b = b_all[sp[valid]].float().flatten(1)
        d = (a - b).abs()
        tol = ATOL + RTOL * b.abs()
        bad = int((d > tol).sum().item())
        bad_cols = (d > tol).sum(dim=1).nonzero().flatten().tolist()
        amax = d.amax(dim=1)
        print("   %s: mismatch=%d/%d elems, bad columns: %s"
              % (name, bad, a.numel(), bad_cols[:16]))
        print("   %s: first-8 column amax: %s"
              % (name, ", ".join("%.3e" % x for x in amax[:8].tolist())))
        if not bad_cols:
            print("   %s: all comparable columns MATCH -> FIA-visible KV is "
                  "identical; suspect FIA's consumption of new_bt" % name)


def verdict(has_default, has_sharded, fia_default, fia_sharded):
    print("== VERDICT")
    if not (has_default and has_sharded):
        print("   Missing one round's write dump (%s); run both layouts with "
              "the same inputs first." % ("default" if not has_default else "sharded"))
        return
    if fia_default is None or fia_sharded is None:
        print("   fia dumps missing; check SGLANG_DEBUG_CP_DUMP_MIN_TOKENS "
              "vs warmup length and whether P/D both fired.")
        return
    for key in ("cu_seqlens_q", "cache_seqlens_kv", "max_seqlen_q"):
        if key in fia_default and key in fia_sharded:
            r = diff(fia_default[key], fia_sharded[key])
            if r[1] is None or r[1] > 0:
                print("   fia metadata %s differs -> FIA metadata bug." % key)
                return
    r = diff(fia_default["q"], fia_sharded["q"])
    if r[1] is None or r[1] > 0:
        print("   fia q differs -> inputs differ between rounds; rerun with "
              "identical requests before drawing conclusions.")
        return
    r = diff(fia_default["attn_out"], fia_sharded["attn_out"])
    if r[1] is None or r[1] > 0:
        print("   attn_out differs while q and metadata match.")
        print("   -> if the write-source alignment above mismatches: the "
              "gathered KV itself is wrong (all_gather / reorder bug).")
        print("   -> if scratch-mapping matched: FIA's consumption of the "
              "sharded metadata (new_bt / my_pages pairing) is the bug.")
        print("   -> if scratch-mapping mismatched: the read-side gather "
              "built a wrong scratch; page-norm shows which pages are bad.")
        return
    print("   All dumped quantities match within tolerance; the corruption "
          "lies further downstream (transfer / D-side / sampler).")


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sglang_cp_dump"
    dumps = load_dumps(directory)
    if not dumps:
        print("No .pt dumps found in %s" % directory)
        return

    by_tag = {}
    for fname, d in dumps:
        by_tag.setdefault(d.get("tag", "?"), []).append((fname, d))

    for fname, d in dumps:
        print("-- %s: tag=%s layer=%s tokens=%s" % (fname, d.get("tag"),
              d.get("layer_id"), d.get("num_tokens")))

    write_default = by_tag.get("cpdump_write_default", [])
    write_sharded = by_tag.get("cpdump_write_sharded", [])
    for fname, d in write_default:
        self_check("default " + fname, d)
    for fname, d in write_sharded:
        self_check("sharded " + fname, d)

    fia_default = [d for _, d in by_tag.get("cpdump_fia", [])
                   if d.get("sharded") is False]
    fia_sharded = [d for _, d in by_tag.get("cpdump_fia", [])
                   if d.get("sharded") is True]
    if fia_default and fia_sharded:
        cross_round(fia_default[0], fia_sharded[0])
    else:
        print("== cross-round: fia dumps incomplete (default=%d sharded=%d)"
              % (len(fia_default), len(fia_sharded)))

    p = infer_page_size(dumps)
    c = None
    for _, d in dumps:
        if d.get("cp_size"):
            c = int(d["cp_size"])
            break
    if p is not None and c:
        print("== geometry: page_size=%d cp_size=%d" % (p, c))
        write_audit(write_default, p, c)
        write_audit(write_sharded, p, c)

    if fia_default and fia_sharded:
        page_norm_table(fia_default[0], "default pid %s" % fia_default[0].get("pid"))
        page_norm_table(fia_sharded[0], "sharded pid %s" % fia_sharded[0].get("pid"))
        scratch_mapping_check(fia_default[0], fia_sharded[0], c)

    if write_default and write_sharded:
        def by_rank(lst):
            out = {}
            for _, d in lst:
                out[int(d.get("cp_rank") or 0)] = d
            return out
        wd, ws = by_rank(write_default), by_rank(write_sharded)
        for r in sorted(set(wd) & set(ws)):
            kv_src_align(wd[r], ws[r])

    verdict(
        bool(write_default), bool(write_sharded),
        fia_default[0] if fia_default else None,
        fia_sharded[0] if fia_sharded else None,
    )


if __name__ == "__main__":
    main()

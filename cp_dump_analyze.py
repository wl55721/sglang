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
  - everything matches           -> corruption happens further downstream
"""

import glob
import os
import sys

import torch

ATOL = 1e-2
RTOL = 1e-2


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
        print("   attn_out differs while q and metadata match -> P-side KV "
              "content or read path differs; check the self-checks above "
              "and the write dumps' kv_src cross-round alignment.")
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

    verdict(
        bool(write_default), bool(write_sharded),
        fia_default[0] if fia_default else None,
        fia_sharded[0] if fia_sharded else None,
    )


if __name__ == "__main__":
    main()

"""Controlled comparison experiment for NPU MoE A2A backends.

Runs the same model, same card count and identical fixed-load benchmarks against
each `--moe-a2a-backend` configuration, then prints a markdown comparison table
relative to the ascend_ops baseline.

Usage (on an NPU machine, inside the sglang repo):

    python test/manual/npu_moe_a2a_benchmark/run_backend_matrix.py \
        --model <path-to-bf16-moe-model> --tp-size 8

fuseep cases require a w8a8-int8 MoE checkpoint (ModelSlim / compressed-tensors;
a bf16 checkpoint loads UnquantizedFusedMoEMethod, which never creates
w13_weight_scale, and forward_fuseep crashes on the first forward). Run them
in a separate pass:

    python test/manual/npu_moe_a2a_benchmark/run_backend_matrix.py \
        --model <w8a8-int8-moe-model> --cases fuseep-2 fuseep-1

Re-aggregate existing result JSONs without launching servers:

    python test/manual/npu_moe_a2a_benchmark/run_backend_matrix.py --collect-only
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import popen_launch_server

THIS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = THIS_DIR / "results"

BASELINE_CASE = "ascend_ops"

# Common server args shared by every case, so the only variable is the A2A backend.
COMMON_SERVER_ARGS = [
    "--trust-remote-code",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disable-radix-cache",
    "--mem-fraction-static",
    0.8,
    "--max-running-requests",
    64,
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    8192,
    "--watchdog-timeout",
    9000,
]

# 8192 is consumed by fuseep only; every deepep case overrides it to <= 1024
# because the DeepEP dispatcher base init asserts
# num_max_dispatch_tokens_per_rank <= 1024 (internode_ll FINISHED_SUM_TAG,
# deepep.py L651), which fires at server start for all deepep modes.
COMMON_ENV = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "TASK_QUEUE_ENABLE": "0",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "8192",
    "DEEPEP_HCCL_BUFFSIZE": "1024",
}

# Decode-sensitive scenario: TPOT dominated.
# "random-ids" generates token ids offline (no ShareGPT download via HF hub,
# which fails behind corporate proxies); seed keeps the workload deterministic.
DECODE_BENCH_ARGS = [
    "--dataset-name",
    "random-ids",
    "--random-input-len",
    128,
    "--random-output-len",
    256,
    "--random-range-ratio",
    1,
    "--max-concurrency",
    32,
    "--num-prompts",
    256,
    "--request-rate",
    "inf",
    "--seed",
    42,
]

# Prefill-throughput scenario: TTFT dominated.
PREFILL_BENCH_ARGS = [
    "--dataset-name",
    "random-ids",
    "--random-input-len",
    4096,
    "--random-output-len",
    64,
    "--random-range-ratio",
    1,
    "--max-concurrency",
    8,
    "--num-prompts",
    64,
    "--request-rate",
    "inf",
    "--seed",
    42,
]

SCENARIOS = {
    "decode": DECODE_BENCH_ARGS,
    "prefill": PREFILL_BENCH_ARGS,
}

CASES = [
    # fuseep cases stay defined but are excluded from the default run: their
    # weights are post-processed by NPUW8A8Int8MoEMethod, the only method with
    # the fuseep hook, so forward_fuseep's layer.w13_weight_scale read needs a
    # w8a8-int8 checkpoint (the fuseep-validated cyankiwi/MiniMax-M2-BF16).
    # They cannot run with the bf16 model of the main pass.
    {
        "name": "ascend_ops",
        "scenarios": ["decode", "prefill"],
        "args": [
            "--moe-a2a-backend",
            "ascend_ops",
            "--moe-ascend-ops-config",
            '{"prefill": "alltoallv", "decode": "low_latency"}',
        ],
        # MC2 decode pads the batch to this value and the kernel hard-limits
        # xDim0(BS) to [1, 512] (aclnnMoeDistributeDispatchV4 tiling check),
        # so the 8192 used by deepep/fuseep prefill would fail here. 64 covers
        # --max-running-requests 64 with minimal padding; prefill (alltoallv)
        # does not use it.
        "env": {"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "64"},
    },
    {
        "name": "deepep-normal",
        "scenarios": ["decode", "prefill"],
        "args": ["--moe-a2a-backend", "deepep", "--deepep-mode", "normal"],
        # Normal dispatch carries actual chunk tokens; the param is only used
        # by TBO, so any value <= 1024 passes the dispatcher init assert.
        "env": {"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512"},
    },
    {
        "name": "deepep-auto",
        "scenarios": ["decode", "prefill"],
        "args": ["--moe-a2a-backend", "deepep", "--deepep-mode", "auto"],
        # Auto prefill goes through the normal dispatch, so prefill is
        # unaffected by this value; decode low_latency batches (<= 64 tokens)
        # fit in 512. Auto's decode phase IS low_latency dispatch, so a
        # standalone low_latency case adds nothing: its request prefill phase
        # also routes through low_latency dispatch, which requires per-rank
        # tokens <= this param (capped at 1024 by the dispatcher init assert,
        # far below the 8192 chunk) and makes it infeasible here.
        "env": {"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512"},
    },
    {
        # fuseep only supports bf16 and defaults to mode 2 (dispatch_ffn_combine).
        "name": "fuseep-2",
        "scenarios": ["decode", "prefill"],
        "args": ["--moe-a2a-backend", "ascend_fuseep", "--fuseep-mode", "2"],
    },
    {
        # Mode 1 executes dispatch_gmm_combine_decode: decode path only.
        "name": "fuseep-1",
        "scenarios": ["decode"],
        "args": ["--moe-a2a-backend", "ascend_fuseep", "--fuseep-mode", "1"],
    },
]

METRIC_KEYS = [
    "mean_tpot_ms",
    "mean_ttft_ms",
    "mean_itl_ms",
    "output_throughput",
    "completed",
]


def warmup(base_url: str) -> None:
    requests.post(
        f"{base_url}/generate",
        json={"text": "The capital of France is", "sampling_params": {"max_new_tokens": 8}},
        timeout=120,
    )


def run_benchmark(base_url: str, scenario: str, output_jsonl: Path) -> dict:
    bench_args = [
        sys.executable,
        "-m",
        "sglang.benchmark.server_traffic",
        "--backend",
        "sglang",
        "--host",
        "127.0.0.1",
        "--port",
        base_url.rsplit(":", 1)[1],
        "--output-file",
        str(output_jsonl),
        *(str(a) for a in SCENARIOS[scenario]),
    ]
    proc = subprocess.run(bench_args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark failed for {scenario}:\n{proc.stdout}\n{proc.stderr}")

    # server_traffic appends one JSON summary line to the --output-file JSONL.
    with open(output_jsonl) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if not lines:
        raise RuntimeError(f"No benchmark result written to {output_jsonl}")
    result = lines[-1]
    return {k: result.get(k) for k in METRIC_KEYS}


def run_case(case: dict, model: str, tp_size: int, port: int, launch_timeout: int) -> None:
    base_url = f"http://127.0.0.1:{port}"
    env = {**COMMON_ENV, **case.get("env", {})}
    other_args = [*COMMON_SERVER_ARGS, "--tp-size", str(tp_size), *case["args"]]

    print(f"\n=== [{case['name']}] launching server on {base_url} ===")
    process = popen_launch_server(
        model,
        base_url,
        timeout=launch_timeout,
        other_args=other_args,
        env=env,
    )
    try:
        for scenario in case["scenarios"]:
            print(f"--- [{case['name']}] scenario: {scenario} ---")
            warmup(base_url)
            output_jsonl = RESULTS_DIR / f"{case['name']}_{scenario}.jsonl"
            metrics = run_benchmark(base_url, scenario, output_jsonl)
            out_file = RESULTS_DIR / f"{case['name']}_{scenario}.json"
            with open(out_file, "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"saved {out_file}: {metrics}")
    finally:
        kill_process_tree(process.pid)
        time.sleep(10)


def collect_and_print() -> None:
    result_files = sorted(RESULTS_DIR.glob("*.json"))
    results = {}
    for path in result_files:
        case_name, _, scenario = path.stem.rpartition("_")
        with open(path) as f:
            results[(case_name, scenario)] = json.load(f)

    for scenario in ("decode", "prefill"):
        rows = [(name, metrics) for (name, scen), metrics in results.items() if scen == scenario]
        if not rows:
            continue
        baseline = next((m for name, m in rows if name == BASELINE_CASE), None)
        print(f"\n### Scenario: {scenario} (baseline: {BASELINE_CASE})\n")
        header = "| case | TPOT ms | TTFT ms | ITL ms | output tok/s | completed | TPOT vs baseline |"
        print(header)
        print("|---|---|---|---|---|---|---|")
        for name, metrics in rows:
            tpot = metrics.get("mean_tpot_ms")
            rel = ""
            if baseline and baseline.get("mean_tpot_ms") and tpot:
                rel = f"{(tpot / baseline['mean_tpot_ms'] - 1) * 100:+.1f}%"
            print(
                f"| {name} | {tpot} | {metrics.get('mean_ttft_ms')} | {metrics.get('mean_itl_ms')} "
                f"| {metrics.get('output_throughput')} | {metrics.get('completed')} | {rel} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="bf16 MoE model path (default: Qwen3-30B-A3B-Instruct-2507)")
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument("--launch-timeout", type=int, default=3600)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["ascend_ops", "deepep-normal", "deepep-auto"],
        help="Subset of cases to run (default: non-fuseep cases; fuseep needs "
        "a w8a8-int8 MoE checkpoint, see the CASES comment)",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only aggregate existing results/ JSONs into a comparison table",
    )
    args = parser.parse_args()

    if args.collect_only:
        collect_and_print()
        return

    from sglang.test.ascend.test_ascend_utils import QWEN3_30B_A3B_INSTRUCT_2507_WEIGHTS_PATH

    model = args.model or QWEN3_30B_A3B_INSTRUCT_2507_WEIGHTS_PATH
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    selected = [c for c in CASES if c["name"] in args.cases]
    for case in selected:
        run_case(case, model, args.tp_size, args.port, args.launch_timeout)

    collect_and_print()


if __name__ == "__main__":
    main()

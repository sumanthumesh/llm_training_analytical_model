"""Sweep (dp, cp, pp, tp, microbatch_size, recompute_activations,
reuse_fwd_weights) configs for the optical topology, at a fixed (global_batch,
seq_len) = (2048, 8192) -- i.e. a fixed ~16M tokens/batch -- and report which
feasible config finishes a batch fastest.

Two-phase, matching how expensive each phase is (see sweep_common.py):

1. Cheap, in-process, all candidates: compute every (dp,cp,pp,tp,mb,recompute,
   reuse) combo's peak per-rank memory footprint and keep only the ones that
   fit --mem-per-npu, then attach one axis_order per distinct way of filling
   the --inner-dim-size interposer (see expand_to_topology_configs below):
   just one when tp fills it, one per dp/cp/pp axis that can share it with
   tp when tp is smaller.

2. Expensive, one real trace_generator.py + simulate() run per surviving
   config, in parallel worker processes. Each gets its own persistent exp dir
   under --output-dir (trace + topology + a result.json), not a throwaway
   tempdir, so you can go back and inspect any specific run afterwards.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

from sweep_common import (
    inner_split_desc,
    memory_feasible_base_configs, generate_trace, simulate_and_report,
    flatten_config_for_result, run_sweep, write_results_csv, print_best,
    add_shard_args, add_fsdp_prefetch_arg, select_shard, results_csv_path, describe_run,
)
from network.gen_opt_topology import generate_opt_edgelist
from tracegen.trace_generator import ring_bandwidth_ratios_from_formulas
import coords

def expand_to_topology_configs(base_configs: list[dict], inner_dim_size: int) -> list[dict]:
    """One config per distinct way of filling an --inner-dim-size interposer.

    The interposer is a fixed --inner-dim-size NPUs (see generate_opt_edgelist):
    tp always sits innermost, and if tp is smaller the next axes inward in
    axis_order fill the rest (coords.inner_split_for_domain_size), possibly
    taking only part of an axis (tp4 with cp8 -> cp2 inside, a 4-interposer
    CP ring outside). Only which part of each axis is inside changes the
    topology; the order of the axes left fully outside doesn't. So every
    permutation of dp/cp/pp (tp last) is tried, and one representative
    axis_order is kept per distinct inner split.

    When tp == inner_dim_size every permutation gives the same split (tp
    alone), and the first permutation, dp,cp,pp,tp, is kept -- the same
    single axis_order (and so the same exp dir names) this sweep always used.
    """
    configs = []
    for base in base_configs:
        sizes = {"dp": base["dp"], "cp": base["cp"], "pp": base["pp"], "tp": base["tp"]}
        seen = set()
        for outer in itertools.permutations(("dp", "cp", "pp")):
            axis_order = outer + ("tp",)
            try:
                split = coords.inner_split_for_domain_size(inner_dim_size, sizes, axis_order)
            except ValueError:
                continue
            key = tuple(sorted((a, k) for a, k in split.items() if k > 1))
            if key in seen:
                continue
            seen.add(key)
            configs.append({**base, "axis_order": axis_order})
    return configs


def run_opt_config(config: dict, exp_dir: str, *, trace_kwargs: dict, topo_kwargs: dict, axis_gaps: bool = False) -> dict:
    trace_path = generate_trace(exp_dir, config, **trace_kwargs)
    inner_dim_size = topo_kwargs["inner_dim_size"]
    inner_split = coords.inner_split_for_domain_size(
        inner_dim_size, {a: config[a] for a in ("dp", "cp", "pp", "tp")}, config["axis_order"])

    # Per-config, not a static split -- the per-axis bandwidth each config
    # actually needs varies with (dp,cp,pp,tp,mb,recompute,reuse), so one
    # fixed ratio under- or over-provisions some rings depending on the
    # config (see ring_bandwidth_ratios_from_formulas's own docstring).
    dp_ratio, cp_ratio, pp_ratio = ring_bandwidth_ratios_from_formulas(
        num_layers=trace_kwargs["num_layers"], kv_heads=trace_kwargs["kv_heads"], q_heads=trace_kwargs["q_heads"],
        head_dim=trace_kwargs["head_dim"], ffn_dim=trace_kwargs["ffn_dim"], vocab=trace_kwargs["vocab"],
        seq_len=trace_kwargs["seq_len"], global_batch=trace_kwargs["global_batch"],
        microbatch_size=config["microbatch_size"],
        dp_degree=config["dp"], cp_degree=config["cp"], pp_degree=config["pp"], tp_degree=config["tp"],
        bytes_per_element=trace_kwargs["bytes_per_element"],
        recompute_activations=config["recompute_activations"], reuse_fwd_fsdp=config["reuse_fwd_weights"],
        inner_split=inner_split,
    )
    edgelist = generate_opt_edgelist(
        inner_dim_size, config["dp"], config["cp"], config["pp"], config["axis_order"],
        topo_kwargs["inner_bandwidth_gbps"], topo_kwargs["inner_latency_ns"],
        topo_kwargs["outer_bandwidth_gbps"], topo_kwargs["outer_latency_ns"],
        [dp_ratio, cp_ratio, pp_ratio], tp=config["tp"],
        ring_multiplier=topo_kwargs["ring_multiplier"],
    )
    edgelist_path = os.path.join(exp_dir, "topology.edgelist")
    with open(edgelist_path, "w") as f:
        f.write(edgelist)

    return simulate_and_report(
        edgelist_path, trace_path, exp_dir,
        peak_perf_tflops=topo_kwargs["peak_perf_tflops"], local_mem_bw_gbyteps=topo_kwargs["local_mem_bw_gbyteps"],
        fixed_overhead_ns=topo_kwargs["fixed_overhead_ns"],
        global_batch=trace_kwargs["global_batch"], seq_len=trace_kwargs["seq_len"],
        extra_result_fields={
            **flatten_config_for_result(config), "num_npus": config["dp"] * config["cp"] * config["pp"] * config["tp"],
            # Same field names ring_sweep.py writes, so results from both line up.
            "dp_ratio": dp_ratio, "cp_ratio": cp_ratio, "pp_ratio": pp_ratio, "ratio_source": "formula_sqrt",
            "inner_domain": inner_split_desc(inner_split, config["axis_order"]),
            "ring_multiplier": topo_kwargs["ring_multiplier"],
            "exp_dir": exp_dir,
        },
        axis_gaps=axis_gaps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-npus", type=int, required=True, help="Total NPU budget (dp*cp*pp*tp must equal this).")
    parser.add_argument("--type", type=str, choices=["opt"], default="opt", help="Topology type (only 'opt' is implemented here -- see dgx_sweep.py).")
    parser.add_argument("--mem-per-npu", type=float, required=True, help="Peak per-rank memory budget, in GB.")
    parser.add_argument("--inner-dim-size", type=int, default=8, help="NPUs per interposer (default 8). Also the max tp. When tp is smaller, dp, cp or pp ranks fill the rest of the interposer, and each choice is simulated as its own config.")
    parser.add_argument("--min-tp", type=int, default=None, help="Minimum tp to consider (default: min(8, --inner-dim-size)). Below --inner-dim-size, part of dp, cp or pp moves inside the interposer.")
    parser.add_argument("--max-tp", type=int, default=None, help="Maximum tp to consider (default: --inner-dim-size). E.g. --min-tp 4 --max-tp 4 simulates only the tp4 configs, skipping tp8 ones already simulated by an earlier sweep.")
    parser.add_argument("--global-batch-size", type=int, default=2048, help="Global batch size (default: 2048).")
    parser.add_argument("--seq-len", type=int, default=8192, help="Sequence length (default: 8192).")
    parser.add_argument("--layers", type=int, default=128)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--q-heads", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--ffn-dim", type=int, default=53248)
    parser.add_argument("--vocab", type=int, default=128000)
    parser.add_argument("--bytes-per-element", type=int, default=2)
    parser.add_argument("--single-comm", action="store_true", help="Pass --single-comm to trace_generator.py (much faster/smaller traces, at the cost of modeling only one representative comm group per collective instead of all of them).")
    add_fsdp_prefetch_arg(parser)
    parser.add_argument("--inner-bandwidth-gbps", type=float, default=7200.0, help="Host-to-interposer bandwidth (default: NVLink 5 class).")
    parser.add_argument("--inner-latency-ns", type=float, default=1000.0)
    parser.add_argument("--outer-bandwidth-gbps", type=float, default=400.0, help="Interposer-to-interposer ring bandwidth budget (default: IB NDR class).")
    parser.add_argument("--outer-latency-ns", type=float, default=1000.0)
    parser.add_argument("--ring-multiplier", type=int, default=1, help="Parallel outer links per ring hop (and per interposer-to-ring port), passed to generate_opt_edgelist. Each link gets the ring's full share of --outer-bandwidth-gbps, so --outer-bandwidth-gbps describes ONE link. A collective uses one of them; concurrent collectives can use the others (default: 1).")
    parser.add_argument("--peak-perf-tflops", type=float, default=2250.0, help="Default: B200 BF16 dense.")
    parser.add_argument("--local-mem-bw-gbyteps", type=float, default=8000.0, help="Local memory (HBM) bandwidth in GB/s (gigaBYTES/sec, not gigabits). Default: B200 HBM3e.")
    parser.add_argument("--fixed-overhead-ns", type=float, default=0.0)
    parser.add_argument("--output-dir", "-o", type=str, default=None, help="Base directory for per-config exp dirs and the results CSV. Required unless --dry-run.")
    parser.add_argument("--max-workers", type=int, default=max(1, os.cpu_count() // 2))
    add_shard_args(parser)
    parser.add_argument("--dry-run", action="store_true", help="Only run phase 1 (memory feasibility) and report how many configs would be simulated, then exit -- no trace/topology/simulate, no --output-dir needed.")
    args = parser.parse_args()

    if not args.dry_run and args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is given.")
    max_tp = args.max_tp if args.max_tp is not None else args.inner_dim_size
    if args.ring_multiplier < 1:
        parser.error(f"--ring-multiplier must be >= 1, got {args.ring_multiplier}.")
    if max_tp > args.inner_dim_size:
        parser.error(f"--max-tp {max_tp} can't exceed --inner-dim-size {args.inner_dim_size}: tp must fit inside one interposer.")

    print("Phase 1: computing mem_footprint for all candidate configs...")
    base_configs = memory_feasible_base_configs(
        args.num_npus, args.mem_per_npu,
        args.global_batch_size, args.seq_len,
        args.layers, args.kv_heads, args.q_heads, args.head_dim, args.ffn_dim, args.vocab,
        args.bytes_per_element, max_tp=max_tp,
        min_tp=args.min_tp if args.min_tp is not None else min(8, args.inner_dim_size),
    )
    configs = expand_to_topology_configs(base_configs, args.inner_dim_size)
    print(f"{len(base_configs)} memory-feasible (dp,cp,pp,tp,mb,recompute,reuse) configs -- {len(configs)} configs total to simulate.")
    if args.num_shards > 1:
        configs = select_shard(configs, args.shard_index, args.num_shards)
        print(f"Shard {args.shard_index} of {args.num_shards} (0-based): running {len(configs)} of those configs.")
    if args.dry_run or not configs:
        sys.exit(0)

    os.makedirs(args.output_dir, exist_ok=True)

    trace_kwargs = dict(
        global_batch=args.global_batch_size, seq_len=args.seq_len,
        num_layers=args.layers, kv_heads=args.kv_heads, q_heads=args.q_heads, head_dim=args.head_dim,
        ffn_dim=args.ffn_dim, vocab=args.vocab, bytes_per_element=args.bytes_per_element,
        single_comm=args.single_comm, fsdp_prefetch=args.fsdp_prefetch,
    )
    topo_kwargs = dict(
        inner_dim_size=args.inner_dim_size,
        inner_bandwidth_gbps=args.inner_bandwidth_gbps, inner_latency_ns=args.inner_latency_ns,
        outer_bandwidth_gbps=args.outer_bandwidth_gbps, outer_latency_ns=args.outer_latency_ns,
        ring_multiplier=args.ring_multiplier,
        peak_perf_tflops=args.peak_perf_tflops, local_mem_bw_gbyteps=args.local_mem_bw_gbyteps,
        fixed_overhead_ns=args.fixed_overhead_ns,
    )
    run_kwargs = dict(trace_kwargs=trace_kwargs, topo_kwargs=topo_kwargs)

    print("Phase 2: generating traces/topologies and simulating...")
    results = run_sweep(configs, args.output_dir, run_opt_config, run_kwargs, args.max_workers, run_info=describe_run(args))

    csv_path = results_csv_path(args.output_dir, args.shard_index, args.num_shards)
    write_results_csv(results, csv_path)
    print(f"\nWrote {len(results)} results to {csv_path}")

    print_best(results, args.global_batch_size, args.seq_len)

"""Static correctness checks for a generated trace.json, without running the
full roofline simulation. The motivating check (same_rank_ordering) is what
caught the fsdp-prefetch under-serialization bug by hand: two COMP nodes that
are meant to represent the same physical rank (here, the same pipeline stage,
the only rank dimension this trace format actually replicates -- see
trace_generator.py's "one rank's worth of compute" scope) must have a path
between them in the DAG, in one direction or the other. If neither is
reachable from the other, the simulator would let them run concurrently,
which isn't physically possible on a single NPU.

COMM-node same-link correctness doesn't need an equivalent static check:
LinkManager reserves physical links at simulation runtime, so it's correct by
construction regardless of DAG wiring. COMP nodes have no analogous runtime
protection (no rank tag, no ComputeManager), so this is the one safety net
available today short of building that.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import defaultdict

import networkx as nx

from analytical.trace_io import load_trace


def infer_pipeline_stages(graph: nx.DiGraph) -> dict[int, int]:
    """Maps each COMP node id -> the pipeline stage it belongs to.

    Inferred entirely from the trace's own node names -- no external --pp/
    --layers arguments needed. Pipeline stage count comes from how many
    distinct "pipeline_stageN" markers appear (the PRE_PIPELINE/POST_PIPELINE
    sync nodes always name theirs); layer count comes from how many distinct
    "layerN" markers appear; layers_per_stage is the two divided, matching
    exactly how trace_generator.py itself assigns layers to stages.
    """
    stage_ids = set()
    layer_ids = set()
    for _, d in graph.nodes(data=True):
        name = d.get("name", "")
        m = re.search(r"pipeline_stage(\d+)", name)
        if m:
            stage_ids.add(int(m.group(1)))
        m = re.search(r"\.layer(\d+)\.", name)
        if m:
            layer_ids.add(int(m.group(1)))

    if not stage_ids or not layer_ids:
        return {}

    num_stages = len(stage_ids)
    num_layers = len(layer_ids)
    if num_layers % num_stages != 0:
        raise ValueError(f"{num_layers} distinct layers not evenly divisible by {num_stages} distinct pipeline stages")
    layers_per_stage = num_layers // num_stages

    node_stage = {}
    for n, d in graph.nodes(data=True):
        if d.get("type") != "COMP":
            continue
        m = re.search(r"\.layer(\d+)\.", d.get("name", ""))
        if m:
            node_stage[n] = int(m.group(1)) // layers_per_stage
    return node_stage


def check_dag_valid(graph: nx.DiGraph) -> list[str]:
    if nx.is_directed_acyclic_graph(graph):
        return []
    cycle = nx.find_cycle(graph)
    return [f"trace is not a DAG, found cycle: {cycle}"]


def check_single_root(graph: nx.DiGraph) -> list[str]:
    roots = [n for n, d in graph.in_degree() if d == 0]
    if len(roots) == 1:
        return []
    names = [graph.nodes[n]["name"] for n in roots]
    return [f"expected exactly 1 root node (no deps), found {len(roots)}: {names}"]


def check_same_rank_ordering(graph: nx.DiGraph) -> list[str]:
    """SYNC/DUMMY nodes are zero-duration -- an ordering gap between them
    can't skew a completion time -- so this only checks COMP nodes, the ones
    that actually consume simulated wall-clock time.
    """
    node_stage = infer_pipeline_stages(graph)
    by_stage: dict[int, list[int]] = defaultdict(list)
    for n, stage in node_stage.items():
        by_stage[stage].append(n)

    violations = []
    for stage, nodes in sorted(by_stage.items()):
        nodes = sorted(nodes)
        # Ancestors computed once per node in this stage rather than a full
        # V x V transitive closure over the whole graph -- much cheaper once
        # a trace has many stages and thousands of nodes.
        ancestors = {n: nx.ancestors(graph, n) for n in nodes}
        for a, b in itertools.combinations(nodes, 2):
            if b not in ancestors[a] and a not in ancestors[b]:
                violations.append(
                    f"stage {stage}: '{graph.nodes[a]['name']}' (id={a}) and "
                    f"'{graph.nodes[b]['name']}' (id={b}) have no path either way -- "
                    f"the simulator would let them run concurrently despite being the same rank"
                )
    return violations


def check_same_rank_ordering_fast(graph: nx.DiGraph) -> list[str]:
    """Same pass/fail verdict as check_same_rank_ordering, in a small
    fraction of the time and memory, so it can run on full-scale traces.

    A stage's COMP nodes are all pairwise ordered exactly when, listed in a
    topological order of the DAG, each one reaches the next: reachability
    is transitive, so a chain of consecutive paths orders every pair, and
    conversely a pair with no path either way leaves at least one
    consecutive gap. So this needs one reachability search per consecutive
    pair (u, v), and that search can skip every node placed after v in the
    topological order, since no such node lies on a path into v. That keeps
    each search to roughly the part of the graph between u and v, instead of
    a full ancestor set per COMP node.

    Each reported pair (u, v) has no path either way: u comes first in a
    topological order, so v can't reach u. The reported pairs are therefore
    a subset of what check_same_rank_ordering lists, and empty exactly when
    that list is: one missing dependency that leaves a node unordered
    against many others shows up here as the gaps around it, not as every
    pair. Use check_same_rank_ordering (lint_trace.py --exhaustive) on a
    failing trace to list every unordered pair.
    """
    node_stage = infer_pipeline_stages(graph)
    if not node_stage:
        return []
    position = {n: i for i, n in enumerate(nx.topological_sort(graph))}
    by_stage: dict[int, list[int]] = defaultdict(list)
    for n, stage in node_stage.items():
        by_stage[stage].append(n)

    succ = graph.succ
    violations = []
    for stage, nodes in sorted(by_stage.items()):
        nodes.sort(key=position.__getitem__)
        for u, v in zip(nodes, nodes[1:]):
            limit = position[v]
            seen = {u}
            stack = [u]
            found = False
            while stack and not found:
                for w in succ[stack.pop()]:
                    if w == v:
                        found = True
                        break
                    if w not in seen and position[w] < limit:
                        seen.add(w)
                        stack.append(w)
            if not found:
                violations.append(
                    f"stage {stage}: '{graph.nodes[u]['name']}' (id={u}) and "
                    f"'{graph.nodes[v]['name']}' (id={v}) have no path either way -- "
                    f"the simulator would let them run concurrently despite being the same rank"
                )
    return violations


CHECKS = [
    ("single_root", check_single_root),
    ("same_rank_ordering", check_same_rank_ordering_fast),
]
# Swapped in for the fast ordering check by run_checks(exhaustive=True) /
# --exhaustive: lists every unordered pair, but is only practical on small
# traces (a full ancestor set per COMP node).
EXHAUSTIVE_ORDERING_CHECK = ("same_rank_ordering (exhaustive)", check_same_rank_ordering)


def run_checks(graph: nx.DiGraph, exhaustive: bool = False) -> int:
    """Runs check_dag_valid and then every check in CHECKS, printing one
    status line per check plus each issue it found, and returns the total
    number of issues. Shared by this script's CLI and trace_generator.py's
    --lint-check, so both apply exactly the same checks.

    exhaustive=True swaps the fast same-rank-ordering check for the
    exhaustive one, which lists every unordered pair instead of only the
    gaps between consecutive COMP nodes. Same pass/fail verdict either way.
    """
    checks = [EXHAUSTIVE_ORDERING_CHECK if name == "same_rank_ordering" else (name, fn) for name, fn in CHECKS] if exhaustive else CHECKS
    total_violations = 0

    dag_violations = check_dag_valid(graph)
    print(f"[dag_valid] {'OK' if not dag_violations else f'{len(dag_violations)} issue(s)'}")
    for v in dag_violations:
        print(f"  - {v}")
    total_violations += len(dag_violations)

    if dag_violations:
        print("\nSkipping remaining checks -- they assume a valid DAG.")
    else:
        for check_name, check_fn in checks:
            violations = check_fn(graph)
            print(f"[{check_name}] {'OK' if not violations else f'{len(violations)} issue(s)'}")
            for v in violations:
                print(f"  - {v}")
            total_violations += len(violations)
            if violations and check_fn is check_same_rank_ordering_fast:
                print("  (these are the gaps between consecutive COMP nodes; lint_trace.py --exhaustive lists every "
                      "unordered pair, but is slow on large traces)")
    return total_violations


def main():
    parser = argparse.ArgumentParser(description="Static correctness checks for a trace.json.")
    parser.add_argument("--trace", type=str, required=True, help="Path to the trace.json file.")
    parser.add_argument("--exhaustive", action="store_true",
                        help="Use the exhaustive same-rank-ordering check, which lists every unordered pair of same-stage "
                             "COMP nodes, instead of the default fast check, which reports only the gaps between consecutive "
                             "ones (same pass/fail verdict). The exhaustive check keeps a full ancestor set per COMP node, so it "
                             "is only practical on small traces; use it to debug a trace that fails.")
    args = parser.parse_args()

    graph = load_trace(args.trace)
    print(f"Loaded {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges from {args.trace}\n")

    total_violations = run_checks(graph, exhaustive=args.exhaustive)

    print()
    if total_violations:
        print(f"FAILED: {total_violations} issue(s) found.")
        sys.exit(1)
    print("PASSED: no issues found.")


if __name__ == "__main__":
    main()

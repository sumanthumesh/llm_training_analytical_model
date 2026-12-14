"""Generate an htsim-style edgelist for the optical (ring) topology:
npus_per_domain NPUs per interposer, each interposer with a local switch, and
interposers connected directly to each other by one static ring per active
outer axis (DP, CP, PP) -- no spine switch. The outer bandwidth budget is
split across the rings by ring_bandwidth_ratios. See topology.py's module
docstring for the edgelist format this produces.

Host h<i> belongs to interposer i // npus_per_domain. tp must be innermost in
axis_order and must fit inside one interposer. If tp < npus_per_domain, the
rest of the interposer is filled by the next axes inward in axis_order (see
coords.inner_split_for_domain_size), e.g. tp4 x cp2 in an 8-NPU interposer.
Traffic between ranks in the same interposer goes over the local switch, and
each axis's outer ring only spans that axis's outer part (cp8 with 2 inside
-> a 4-interposer CP ring). With tp == npus_per_domain (the default when tp
isn't given) the interposer is exactly one tp group, as before.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple, Dict

from network.visualize import visualize_edgelist_file

from itertools import product

import coords


def generate_opt_edgelist(
    npus_per_domain: int,
    dp: int,
    cp: int,
    pp: int,
    axis_order: tuple,
    inner_bandwidth_gbps: float,
    inner_latency_ns: float,
    outer_bandwidth_gbps: float,
    outer_latency_ns: float,
    ring_bandwidth_ratios: List[float],
    queue_bytes: int = 65536,
    switch_latency_ns: float = 0,
    tp: int | None = None,
    ring_multiplier: int = 1,
) -> str:
    #Architecture description
    #There are N npus per interposer
    #Each interposer has a local OCS that connects the N npus
    #Each OCS also connects to other interposer's OCS
    #There is no spine switch that connects all the interposers together, instead they are directly connected
    #We normally have TP,DP,CP,PP parallelism axes
    #We are assuimng TP is within the interposer
    #So we will create a ring between interposers for DP,CP and PP.
    #There will be three links coming out of each interposer. One will connect to the next interposer in the DP ring, one will connect to the next interposer in the CP ring and one will connect to the next interposer in the PP ring
    #The bandwidth allocated to each of rings will be based on the ring_bandwidth_ratios parameter. The sum of the ratios should be 1.0 and correspond to outer_bandwidth_gbps. For example if the ratios are [0.5,0.3,0.2] then the DP ring will get 50% of the outer_bandwidth_gbps, CP ring will get 30% and PP ring will get 20%.
    assert len(ring_bandwidth_ratios) == 3, f"ring_bandwidth_ratios must be [dp_ratio, cp_ratio, pp_ratio], got {ring_bandwidth_ratios}"
    assert abs(sum(ring_bandwidth_ratios) - 1.0) < 1e-9, f"ring_bandwidth_ratios must sum to 1.0, got {ring_bandwidth_ratios}"
    dp_ratio, cp_ratio, pp_ratio = ring_bandwidth_ratios
    #ring_multiplier: number of parallel outer links per ring hop, each at the
    #axis's full outer_bandwidth_gbps * ratio. The interposer's link into that
    #axis's outer switch is multiplied too -- otherwise that single link would
    #still admit one collective at a time and the extra ring links could never
    #be used concurrently. Parallel links are separate units in the analytical
    #model: one collective uses at most one of them, another concurrent
    #collective can use the next (see topology._add_directed_link).
    if not isinstance(ring_multiplier, int) or ring_multiplier < 1:
        raise ValueError(f"ring_multiplier must be an integer >= 1, got {ring_multiplier!r}")

    # The whole ring architecture assumes tp is the interposer-local axis --
    # unlike gen_dgx_topology.py, there's no flexibility here about which
    # axis sits innermost, so this is the one hard constraint on axis_order
    # rather than something derived from npus_per_domain.
    if axis_order[-1] != "tp":
        raise ValueError(
            f"gen_opt_topology.py requires tp to be innermost in --axis-order (got {','.join(axis_order)}): "
            "the interposer is always the tp-local domain in this architecture."
        )
    # How much of each axis lives inside one interposer. With tp ==
    # npus_per_domain this is {tp: tp, dp: 1, cp: 1, pp: 1} and everything
    # below is unchanged from the tp-only interposer.
    if tp is None:
        tp = npus_per_domain
    full_sizes = {"dp": dp, "cp": cp, "pp": pp}
    inner_split = coords.inner_split_for_domain_size(npus_per_domain, {**full_sizes, "tp": tp}, axis_order)
    if inner_split["tp"] != tp:
        raise ValueError(f"tp={tp} doesn't fit inside an interposer of {npus_per_domain} NPUs")
    # From here on dp/cp/pp are the OUTER sizes: the number of interposers
    # along each axis, i.e. each axis's ring length.
    dp, cp, pp = (full_sizes[a] // inner_split[a] for a in ("dp", "cp", "pp"))
    inner_desc = "x".join(f"{a}{inner_split[a]}" for a in axis_order if inner_split[a] > 1)

    # dp/cp/pp's relative order among themselves (tp excluded) is what
    # domain_coords/domain_id below actually use -- see coords/__init__.py.
    # Domain d holds ranks [d*npus_per_domain, (d+1)*npus_per_domain), so its
    # index is a mixed-radix number over the outer sizes in the same order.
    outer_axis_order = tuple(a for a in axis_order if a != "tp")
    outer_sizes = {"dp": dp, "cp": cp, "pp": pp}

    num_domains = dp * cp * pp
    num_hosts = npus_per_domain * num_domains

    def domain_coords(domain: int) -> tuple[int, int, int]:
        # Interposer `domain`'s hosts are h[domain*npus_per_domain :
        # (domain+1)*npus_per_domain], same contiguous-tp-block convention as
        # gen_dgx_topology.py -- consistent with trace_generator.py's own
        # numbering as long as both were given the same --axis-order.
        c = coords.rank_to_coords(domain, outer_sizes, outer_axis_order)
        return c["dp"], c["cp"], c["pp"]

    def domain_id(d: int, c: int, p: int) -> int:
        return coords.coords_to_rank({"dp": d, "cp": c, "pp": p}, outer_sizes, outer_axis_order)



    def get_all_axis_switches(axis:str)->List[List[int]]:

        axis_size = {"dp": dp, "cp": cp, "pp": pp}

        if axis_size[axis] == 1:
            print(f"Axis {axis} has size 1, skipping")
            return []

        permute_axes = set(["dp", "cp", "pp"]) - set([axis])
        print(f"Permute axes for {axis} are {permute_axes}")
        ring_axis = axis

        #Pick a unique combo of permute axes.
        #The switches in this ring will be the permutation of ring axis across all ring axis values
        rings:List[List[int]] = []
        px1,px2 = permute_axes
        for p1,p2 in product(range(axis_size[px1]), range(axis_size[px2])):
            ring = []
            for ring_idx in range(axis_size[ring_axis]):
                # print(f"Ring for {ring_axis} with {px1}={p1} and {px2}={p2} and {ring_axis}={ring_idx}")
                match ring_axis:
                    case "dp":
                        d = ring_idx
                        c = p1 if px1 == "cp" else p2
                        p = p1 if px1 == "pp" else p2
                    case "cp":
                        d = p1 if px1 == "dp" else p2
                        c = ring_idx
                        p = p1 if px1 == "pp" else p2
                    case "pp":
                        d = p1 if px1 == "dp" else p2
                        c = p1 if px1 == "cp" else p2
                        p = ring_idx
                domain_id_ = domain_id(d,c,p)
                # ring.append((d,c,p))
                ring.append(domain_id_)
            rings.append(ring)  
        return rings                  

    dp_rings = get_all_axis_switches("dp")
    cp_rings = get_all_axis_switches("cp")
    pp_rings = get_all_axis_switches("pp")
    print(f"DP rings: {dp_rings}")
    print(f"CP rings: {cp_rings}")
    print(f"PP rings: {pp_rings}")

    # Outer-switch blocks are assigned sequentially to whichever axes are
    # actually active (size > 1), in dp/cp/pp order -- NOT a fixed
    # dp=block0/cp=block1/pp=block2 split, since that breaks as soon as an
    # earlier axis is inactive while a later one isn't (e.g. dp=1, cp>1,
    # pp>1 would otherwise point cp's block at pp's switches and pp's block
    # past the end of the allocated range).
    active_axes = [name for name, size in (("pp", pp), ("cp", cp), ("dp", dp)) if size > 1]
    print(active_axes)
    axis_block_start = {name: num_domains + i * num_domains for i, name in enumerate(active_axes)}

    # Fixed by name, not by position in active_axes: visualize.py decodes
    # this back into a human label via a fixed {1:"dp",2:"cp",3:"pp"} dict,
    # which only stays correct if a given axis always gets the same id
    # regardless of which other axes happen to be active in this run (the
    # same "position-dependent assignment breaks when an axis is skipped"
    # bug as axis_block_start above, just surfacing as a wrong legend label
    # instead of a wrong switch id).
    axis_id = {"dp": 1, "cp": 2, "pp": 3}

    def outer_switch(axis: str, domain: int) -> str:
        return f"s{axis_block_start[axis] + domain}"

    def ring_link_pairs(axis: str, ring: List[int]) -> List[Tuple[int, int]]:
        #Consecutive (domain, next_domain) pairs around the ring, closing from
        #the last domain back to the first. DP/CP rings are one-way (a ring
        #collective only ever sends to the next rank). PP rings are emitted
        #as two-way links instead: pipeline transfers go stage i -> i+1 in
        #forward and stage i -> i-1 in backward, and on a one-way ring every
        #backward transfer would have to go the long way round (pp-1 hops).
        #A two-member ring's closing pair is the same pair reversed, which a
        #two-way link already covers, so it's emitted once.
        if axis == "pp" and len(ring) == 2:
            return [(ring[0], ring[1])]
        return [(domain, ring[(i + 1) % len(ring)]) for i, domain in enumerate(ring)]

    ring_link_direction = {"dp": "uni", "cp": "uni", "pp": "bi"}

    #If there is a ring of size N, then there will be N links in that ring
    #(one two-way link for a two-member PP ring, see ring_link_pairs)
    ring_links = sum(len(ring_link_pairs(axis, ring)) for axis, rings in (("dp", dp_rings), ("cp", cp_rings), ("pp", pp_rings)) for ring in rings)
    #We will have one on-interposer switch per interposer and upto three outer-dim switches: one for DP,CP and PP
    num_switches = (1 + len(active_axes)) * num_domains
    #Each on-interposer switch connects to upto three outer-dim switches, one for each ring
    inner_to_outer_links = len(active_axes) * num_domains * ring_multiplier
    #Host to on-interposer (inner) links
    host_to_inner_links = num_hosts
    ring_links *= ring_multiplier
    num_links = host_to_inner_links + inner_to_outer_links + ring_links


    if inner_desc == f"tp{tp}":
        header = f"# {npus_per_domain} NPUs/domain x {num_domains} domain(s) (dp={dp}, cp={cp}, pp={pp})"
    else:
        header = (f"# {npus_per_domain} NPUs/domain ({inner_desc}) x {num_domains} domain(s) "
                  f"(outer dp={dp}, cp={cp}, pp={pp}; full dp={full_sizes['dp']}, cp={full_sizes['cp']}, pp={full_sizes['pp']}, tp={tp})")
    if ring_multiplier > 1:
        header += f" ring_multiplier={ring_multiplier}"
    lines = [
        f"{header} -- optical topology, interposers ring-connected directly, no spine, axis_order={','.join(axis_order)}",
        f"Axis_order {','.join(axis_order)}",
        f"Hosts {num_hosts}",
        f"Switches {num_switches}",
        f"Links {num_links}",
        "",
        f"Default_speed_Gbps {inner_bandwidth_gbps}",
        f"Default_latency_ns {inner_latency_ns}",
        f"Default_queue_bytes {queue_bytes}",
        f"Default_switch_latency_ns {switch_latency_ns}",
        "",
    ]
    #Inner/On interposer switches
    for domain in range(num_domains):
        lines.append(f"switch s{domain} switch_latency_ns {switch_latency_ns}")
    #Outer/Ring switches
    for switch_id in range(num_domains, num_switches):
        lines.append(f"switch s{switch_id} switch_latency_ns {switch_latency_ns}")
    lines.append("")

    # Host -> local OCS links: no override, so these inherit the defaults
    # above (inner_bandwidth_gbps/inner_latency_ns) -- same pattern as
    # gen_dgx_topology.py's host-leaf links.
    for domain in range(num_domains):
        leaf = f"s{domain}"
        for local_idx in range(npus_per_domain):
            host = domain * npus_per_domain + local_idx
            lines.append(f"link h{host} {leaf} direction bi")
    lines.append("")

    axis_ratio = {"pp": pp_ratio, "cp": cp_ratio, "dp": dp_ratio}
    axis_rings = {"pp": pp_rings, "cp": cp_rings, "dp": dp_rings}

    # Inner OCS to Outer OCS links: each active axis gets
    # outer_bandwidth_gbps * its ratio of the interposer's port budget.
    # Latency is hardcoded to 0: this link doesn't physically exist (the
    # outer-dim switches are a modeling device, not a real hop), so
    # outer_latency_ns belongs entirely on the outer-outer ring link below,
    # which IS the real inter-interposer hop.
    for domain in range(num_domains):
        inner_switch = f"s{domain}"
        for axis in active_axes:
            lines.extend([
                f"link {inner_switch} {outer_switch(axis, domain)} direction bi "
                f"speed_Gbps {outer_bandwidth_gbps * axis_ratio[axis]} latency_ns 0 axis_id 0"
            ] * ring_multiplier)
    lines.append("")

    # Outer OCS to Outer OCS ring links: one ring per (other two axes')
    # coordinate combination, per get_all_axis_switches -- closes from the
    # last domain in each ring back to the first. Ratio-scaled the same as
    # the inner-to-outer link above (outer_bandwidth_gbps * the axis's
    # ratio), so each axis's ring runs at its share of the budget end to end.
    for axis in active_axes:
        # print(f"Generating links for {axis} ring(s) (outer bandwidth ratio {axis_ratio[axis]})")
        for ring in axis_rings[axis]:
            # print(f"  Generating links for ring {ring}")
            for domain, next_domain in ring_link_pairs(axis, ring):
                lines.extend([
                    f"link {outer_switch(axis, domain)} {outer_switch(axis, next_domain)} direction {ring_link_direction[axis]} "
                    f"speed_Gbps {outer_bandwidth_gbps*axis_ratio[axis]} latency_ns {outer_latency_ns} axis_id {axis_id[axis]}"
                ] * ring_multiplier)
        lines.append("\n")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Generate an htsim edgelist for the ring-connected-OCS optical topology."
    )
    parser.add_argument("-a", "--npus-per-domain", type=int, required=True, help="NPUs per interposer.")
    parser.add_argument("--tp", type=int, default=None, help="Tensor-parallel degree (default: --npus-per-domain). If smaller, the next axes inward in --axis-order fill the rest of each interposer.")
    parser.add_argument("--dp", type=int, required=True, help="Data-parallel degree.")
    parser.add_argument("--cp", type=int, required=True, help="Context-parallel degree.")
    parser.add_argument("--pp", type=int, required=True, help="Pipeline-parallel degree.")
    parser.add_argument(
        "--axis-order",
        type=coords.axis_order_arg,
        default=coords.DEFAULT_AXIS_ORDER,
        help="Outermost-to-innermost nesting of dp,cp,pp,tp into one global NPU rank, comma-separated "
             f"(default: {','.join(coords.DEFAULT_AXIS_ORDER)}). Must end in tp (the interposer is always "
             "the tp-local domain here) and must match whatever order trace_generator.py was invoked with."
    )
    parser.add_argument("--inner-bandwidth-gbps", type=float, required=True, help="Bandwidth from a host to its interposer's local OCS.")
    parser.add_argument("--inner-latency-ns", type=float, required=True, help="Latency from a host to its interposer's local OCS.")
    parser.add_argument("--outer-bandwidth-gbps", type=float, required=True, help="Bandwidth budget split across the DP/CP/PP OCS-to-OCS rings, per --ring-ratios.")
    parser.add_argument("--outer-latency-ns", type=float, required=True, help="Latency of the OCS-to-OCS ring links.")
    parser.add_argument("--switch-latency-ns", type=float, default=0, help="Processing latency of each interposer's OCS (default: 0).")
    parser.add_argument("--queue-bytes", type=int, default=65536, help="Default queue size in bytes (default: 65536).")
    parser.add_argument("--ring-multiplier", type=int, default=1, help="Parallel outer links per ring hop (and per interposer-to-ring port), each at the axis's full share of --outer-bandwidth-gbps, i.e. --outer-bandwidth-gbps describes ONE link. A collective uses one of them; concurrent collectives can use the others (default: 1).")
    parser.add_argument("--ring-ratios", type=float, nargs=3, default=[1/3, 1/3, 1/3], metavar=("DP_RATIO", "CP_RATIO", "PP_RATIO"), help="Ratios of outer bandwidth to allocate to the DP, CP, PP rings. Must sum to 1.0.")
    parser.add_argument("-o", "--output", type=str, default="topology.edgelist", help="Output edgelist path.")
    parser.add_argument("-v", "--visualize", action="store_true", help="Also render an .svg visualization next to --output (same path, .svg extension).")
    args = parser.parse_args()

    normalized_ratios = [r / sum(args.ring_ratios) for r in args.ring_ratios]

    edgelist = generate_opt_edgelist(
        args.npus_per_domain,
        args.dp,
        args.cp,
        args.pp,
        args.axis_order,
        args.inner_bandwidth_gbps,
        args.inner_latency_ns,
        args.outer_bandwidth_gbps,
        args.outer_latency_ns,
        normalized_ratios,
        args.queue_bytes,
        args.switch_latency_ns,
        tp=args.tp,
        ring_multiplier=args.ring_multiplier,
    )
    with open(args.output, "w") as f:
        f.write(edgelist)

    tp = args.tp if args.tp is not None else args.npus_per_domain
    num_hosts = args.dp * args.cp * args.pp * tp
    num_domains = num_hosts // args.npus_per_domain
    print(f"Wrote {args.output}: {num_hosts} hosts across {num_domains} interposer(s) (dp={args.dp}, cp={args.cp}, pp={args.pp}, tp={tp}) of {args.npus_per_domain} NPUs each (axis_order={','.join(args.axis_order)})")

    if args.visualize:
        svg_path = os.path.splitext(args.output)[0] + ".svg"
        visualize_edgelist_file(args.output, output_path=svg_path)


if __name__ == "__main__":
    main()

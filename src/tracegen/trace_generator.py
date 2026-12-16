import argparse
import csv
import functools
import math
import os
import sys
import json
import time
import sympy
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Any, ClassVar, Set, Tuple
from itertools import product
import numpy as np
import enum

from tracegen import mem_footprint
from tracegen import compress
from tracegen import analyze_trace
import coords

L = sympy.symbols("L")
H_k = sympy.symbols("H_k")
H_q = sympy.symbols("H_q")
H_g = H_q/H_k
D_h = sympy.symbols("D_h")
D = D_h*H_q
D_ff = sympy.symbols("D_ff")
V = sympy.symbols("V")
dp = sympy.symbols("dp")
pp = sympy.symbols("pp")
cp = sympy.symbols("cp")
tp = sympy.symbols("tp")
B = sympy.symbols("B")
S = sympy.symbols("S")
M = sympy.symbols("M")

SUBSTITUTE_VALUES = dict()
# SUBSTITUTE_VALUES = {
#     L: 128,
#     H_k: 8,
#     H_q: 128,
#     D_h: 128,
#     D_ff: 53248,
#     V: 128000,
#     dp: 4,
#     pp: 16,
#     cp: 1,
#     tp: 8,
#     B: 32*4,
#     S: 8192,
#     M: 2
# }

# DP/PP/CP/TP/etc. below and RESOLVED_SHARDING_FORMULAS further down are
# resolved by resolve_constants(), called once SUBSTITUTE_VALUES has actually
# been populated (see __main__) -- SUBSTITUTE_VALUES starts empty now that
# it's filled in from CLI args rather than hardcoded here, so resolving them
# eagerly at module-load time, before argparse has even run, doesn't work
# (there's nothing to substitute yet).

MAX_COMM_GROUPS_PER_COMM = 1
#Bytes per element for MatMul.tensor_size_numeric -- 2 (bf16/fp16) is the
#de facto default training precision; overridden from --bytes-per-element.
BYTES_PER_ELEMENT = 2
#Whether backward can assume forward's fsdp_all_gather left weights resident
#-- overridden from --reuse-fwd-fsdp; False (the flag's own default) means
#backward re-fetches them itself on its first microbatch on each stage.
REUSE_FWD_FSDP = False
#When each pipeline stage's first-microbatch forward fsdp_all_gathers may
#start -- overridden from --fsdp-prefetch:
#  "layer": the original schedule. Layer l+1's gather starts when layer l
#    starts (one layer ahead), and a stage's FIRST layer gathers only once
#    that layer's own pre_layer_sync fires, i.e. once microbatch 0 has
#    arrived from the previous stage. During pipeline fill the stages
#    therefore gather their weights one after another, even though every
#    stage but the first sits idle waiting for its input until then.
#  "stage" (default): a stage starts gathering at step start, independent of
#    its input. With REUSE_FWD_FSDP the gathered weights stay resident for
#    the whole step anyway (mem_footprint.py pins them), so all of the
#    stage's gathers run back-to-back in layer order from step start, at no
#    extra memory. Without REUSE_FWD_FSDP weights are dropped after use and
#    the memory model assumes at most one layer gathered ahead, so only the
#    first layer's gather moves to step start; later layers keep the
#    one-layer-ahead prefetch.
FSDP_PREFETCH = "stage"
#"stage" gathers that wait for nothing but the start of the step. They are
#parked here when created and hung off the step's single root -- mb0's
#stage-0 pre_pipeline_sync, a zero-duration SYNC at t=0 -- as soon as that
#node exists (see forward_pipeline_stage), so the trace keeps exactly one
#root (lint_trace.check_single_root) without changing any timing.
_STEP_START_GATHERS:List["Node"] = []
STEP_START_NODE_ID = None
#Whether activations are recomputed in the backward pass (dropped after
#forward, regenerated via single_layer_recompute right before backward
#needs them -- the standard "activation checkpointing" memory/compute
#tradeoff) rather than kept resident the whole fwd/bwd gap -- overridden
#from --recompute-activations; False (the flag's own default) means
#activations stay resident and no recompute nodes get added.
RECOMPUTE_ACTIVATIONS = False
#Outermost-to-innermost nesting of the 4 parallelism axes into one global
#NPU rank -- overridden from --axis-order. AXIS_STRIDES (set by
#resolve_constants from this) is what node_id_from_axes actually uses; this
#must match whatever axis order the topology (gen_dgx_topology.py /
#gen_opt_topology.py) was generated with, or comm_group ids will reference
#the wrong physical NPUs. See coords/__init__.py.
AXIS_ORDER = coords.DEFAULT_AXIS_ORDER

@dataclass
class Node:

    _next_id: ClassVar[int] = 0
    _all_nodes: ClassVar[Dict[int, "Node"]] = {}

    id:int = field(init=False)
    type:str
    subtype:str
    name:str
    comm_group:List
    size:int
    deps:List
    comps:List = field(default_factory=list)

    def __post_init__(self):
        self.id = Node._next_id
        Node._all_nodes[self.id] = self
        Node._next_id += 1

def make_comm_node(subtype:str, name:str, comm_group:List, size, deps:List, degree:int) -> Node:
    """Creates a COMM node for a real collective, or a DUMMY node if the
    parallelism dimension it's over has degree 1 (e.g. a CP all-gather when
    cp=1 has no other rank to gather from -- it's a no-op, not a collective).
    Keeps the original subtype for traceability; comm_group/size are emptied
    since there's nothing to communicate.
    """
    if degree == 1:
        return Node("DUMMY", subtype, name, [], 0, deps)
    return Node("COMM", subtype, name, comm_group, size, deps)

def make_comp_node(subtype:str, name:str, deps:List, comps:List)->Node:
    return Node(
        "COMP",
        subtype,
        name,
        [],
        0,
        deps,
        comps
    )

sharded_weight_sizes = {
    "W_k": D*H_k/tp*D_h,
    "W_v": D*H_k/tp*D_h,
    "W_q": D*H_q/tp*D_h,
    "W_oA": H_q/tp*D_h*D,
    "W_1": D*D_ff/tp,
    "W_2": D*D_ff/tp,
    "W_oF": D_ff/tp*D
}

def per_layer_weight_sizes():
    #Note these are already sharded across tp
    total = sum(sharded_weight_sizes.values())
    return total

def per_layer_gradient_sizes():
    #Assuming grdient size is same as weight size
    return per_layer_weight_sizes()

#Memoizes (str(expr), int(expr.subs(SUBSTITUTE_VALUES))) by expression. A
#full trace constructs thousands of MatMuls, but there are only a few dozen
#distinct FLOPs/tensor_size formulas among them -- the same shapes recur
#identically on every layer and every microbatch -- so without this, both
#sympy's .subs() (real symbolic-tree substitution, not a dict lookup) and its
#str() printer (also real tree-walking work) get redone thousands of times
#over for answers that were already computed. This was the dominant cost in
#trace generation once per-matmul comps were added.
_MATMUL_EXPR_CACHE:Dict[sympy.Expr, Tuple[str,int]] = {}

def _resolve_expr(expr:sympy.Expr) -> Tuple[str,int]:
    if expr not in _MATMUL_EXPR_CACHE:
        _MATMUL_EXPR_CACHE[expr] = (str(expr), int(expr.subs(SUBSTITUTE_VALUES)))
    return _MATMUL_EXPR_CACHE[expr]

@dataclass
class MatMul:
    name:str
    inputA:List[sympy.Expr]
    inputB:List[sympy.Expr]
    contracting_dims:List[sympy.Expr]
    output:List[sympy.Expr]
    #Explicit FLOPs expression, for ops the generic union-of-dims rule below
    #can't express (see ATTN_CORE_FLOPS). None = use the generic rule.
    flops_override:sympy.Expr | None = None
    FLOPs:sympy.Expr = field(init=False)
    FLOPs_str:str = field(init=False)
    FLOPs_numeric:int = field(init=False)
    tensor_size:sympy.Expr = field(init=False)
    tensor_size_str:str = field(init=False)
    tensor_size_numeric:int = field(init=False)

    def __post_init__(self):
        #Every contracting dim must actually be shared by both operands -- an
        #easy typo to make by hand, and one that would silently skew FLOPs.
        assert set(self.contracting_dims) <= set(self.inputA) & set(self.inputB), \
            f"{self.name}: contracting_dims {self.contracting_dims} not present in both inputA and inputB"
        #2 * (product of every dim appearing in either operand): each
        #contracting dim appears in both inputA and inputB but only once in
        #their union, so this is exactly 2 * output_size * contracted_size --
        #one multiply and one add per MAC -- without needing output at all.
        if self.flops_override is not None:
            self.FLOPs = self.flops_override
        else:
            self.FLOPs = 2 * sympy.prod(set(self.inputA) | set(self.inputB))
        self.FLOPs_str, self.FLOPs_numeric = _resolve_expr(self.FLOPs)
        #Total element count moved for this op -- inputA + inputB + output,
        #each its own product (not a union: unlike FLOPs, a dim shared between
        #operands still occupies real memory in both, so it's counted twice).
        #Stays in elements, precision-agnostic, like a shape; the numeric
        #version below is where a concrete dtype width gets applied, for the
        #roofline model's memory-bound term (bytes_moved / bandwidth).
        self.tensor_size = sympy.prod(self.inputA) + sympy.prod(self.inputB) + sympy.prod(self.output)
        tensor_size_str, tensor_size_numeric = _resolve_expr(self.tensor_size)
        self.tensor_size_str = tensor_size_str
        self.tensor_size_numeric = tensor_size_numeric * BYTES_PER_ELEMENT

    def __str__(self):
        return f"[{','.join(str(x) for x in self.inputA)}] x [{','.join(str(x) for x in self.inputB)}] -> [{','.join(str(x) for x in self.output)}]"

#FLOPs of each attention-core matmul (Q@K^T, S@V and their four backward
#matmuls), per rank: H_q/tp query heads x S/cp query tokens x S keys x D_h.
#Needed because under GQA the KV-head dim H_k/tp is not an independent loop --
#each query head reads KV head q // (H_q/H_k) -- but it is a different symbol
#from H_q/tp, so the generic union-of-dims rule would multiply it in
#(Q@K, S@V, dA@Vhat, dS@Khat: off by H_k/tp), and an output-based rule would
#miss the hidden sum over the query heads of a group (S@dA, dS@Q: dK/dV).
ATTN_CORE_FLOPS = 2*M*(S/cp)*S*D_h*H_q/tp

sharding_formulas = {
    "fwd_cp_all_gather_kv" : 2*M*S*H_k/tp*D_h,
    "fwd_tp_reduce_scatter_attn" : M*S/cp*D,
    "fwd_tp_reduce_scatter_ffn" : M*S/cp*D,
    "fwd_fsdp_all_gather" : per_layer_weight_sizes(),
    "bwd_tp_reduce_scatter_ffn" : M*S/cp*D,
    "bwd_cp_reduce_scatter_kv" : 2*M*S*H_k/tp*D_h,
    "bwd_tp_reduce_scatter_attn" : M*S/cp*D,
    "bwd_fsdp_reduce_scatter" : per_layer_gradient_sizes(),
    "bwd_cp_all_reduce" : per_layer_gradient_sizes()/dp,
    # Sequence parallelism: the activation/gradient handed across a pipeline
    # stage boundary (X in forward, dX in backward) rests TP-sharded
    # ([M,S/cp/tp,D], same shape as X/dX everywhere else under SP) --
    # get_pp_transfer_comm_groups already does one independent point-to-point
    # hop per (dp,cp,tp) triple (never a collective across tp), so each hop
    # only ever needs to carry that one tp-rank's own shard, not the full
    # [M,S/cp,D] a replicated (pre-SP) activation would have required.
    "pipeline_transfer" : M*S/cp/tp*D,
    # Sequence parallelism: X/RA rest sharded across TP ([M,S/cp/tp,D]) and
    # are gathered to the full [M,S/cp,D] whenever a TP-sharded matmul (or a
    # wgrad needing the full activation) needs them. Like every size here,
    # this is the full unsharded buffer -- an all-gather's output, a
    # reduce-scatter's input -- so it equals the tp_reduce_scatter sizes
    # above; each rank's shard is 1/tp of it. Together one all-gather and one
    # reduce-scatter move the same bytes as the all-reduce they replace.
    "fwd_tp_all_gather_x" : M*S/cp*D,
    "fwd_tp_all_gather_ra" : M*S/cp*D,
    "bwd_tp_all_gather_dA_o" : M*S/cp*D,
    "bwd_tp_all_gather_dF_o" : M*S/cp*D,
}

def resolve_constants():
    """(Re)computes the plain-int module constants (DP/PP/CP/TP/...) and
    RESOLVED_SHARDING_FORMULAS from the current SUBSTITUTE_VALUES. Must be
    called once SUBSTITUTE_VALUES is fully populated -- from CLI args, see
    __main__ -- and before any trace generation, since every generation
    function reads these as globals rather than resolving them itself: doing
    the sympy .subs() substitution once here instead of inside every function
    (node_id_from_axes alone used to do it tens of thousands of times per
    run) is what keeps generation fast. See git history if you need the
    reasoning spelled out further.
    """
    global DP, PP, CP, TP, NUM_LAYERS, GLOBAL_BATCH_SIZE, MICROBATCH_SIZE, NUM_MICROBATCHES, RESOLVED_SHARDING_FORMULAS, AXIS_STRIDES
    DP = int(dp.subs(SUBSTITUTE_VALUES))
    PP = int(pp.subs(SUBSTITUTE_VALUES))
    CP = int(cp.subs(SUBSTITUTE_VALUES))
    TP = int(tp.subs(SUBSTITUTE_VALUES))
    NUM_LAYERS = int(L.subs(SUBSTITUTE_VALUES))
    GLOBAL_BATCH_SIZE = int(B.subs(SUBSTITUTE_VALUES))
    MICROBATCH_SIZE = int(M.subs(SUBSTITUTE_VALUES))
    NUM_MICROBATCHES = GLOBAL_BATCH_SIZE // (MICROBATCH_SIZE * DP)
    RESOLVED_SHARDING_FORMULAS = {key: formula.subs(SUBSTITUTE_VALUES) * BYTES_PER_ELEMENT for key, formula in sharding_formulas.items()}
    #Per-axis stride in fixed (dp,cp,pp,tp) positional order -- node_id_from_axes
    #always receives/returns coords in that fixed position order regardless of
    #AXIS_ORDER; this is the only place AXIS_ORDER actually changes anything,
    #by controlling which position gets the biggest stride.
    _strides = coords.strides({"dp": DP, "cp": CP, "pp": PP, "tp": TP}, AXIS_ORDER)
    AXIS_STRIDES = (_strides["dp"], _strides["cp"], _strides["pp"], _strides["tp"])



def pipeline_stage_from_layer_id(layer_id:int,num_layers:int) -> int:
    layers_per_stage = num_layers // PP
    return layer_id // layers_per_stage

# def node_id_from_axes(d,c=0,p=0,t=0):
def node_id_from_axes(dims):
    #All inputs are lists or arrays, always in fixed (dp,cp,pp,tp) positional
    #order regardless of --axis-order -- AXIS_STRIDES (set by
    #resolve_constants from AXIS_ORDER) is what actually determines how these
    #combine into one global id, so every caller keeps using this same fixed
    #calling convention no matter what order is configured.
    d = dims[0]
    c = dims[1]
    p = dims[2]
    t = dims[3]
    return int(d*AXIS_STRIDES[0] + c*AXIS_STRIDES[1] + p*AXIS_STRIDES[2] + t*AXIS_STRIDES[3])

def axes_from_node_id(node_id:int):
    c = coords.rank_to_coords(node_id, {"dp": DP, "cp": CP, "pp": PP, "tp": TP}, AXIS_ORDER)
    return c["dp"], c["cp"], c["pp"], c["tp"]

def get_pp_transfer_comm_groups(from_stage:int,to_stage:int):
    comm_group_coords = []

    for d in range(DP):
        for c in range(CP):
            for t in range(TP):
                comm_group_coords.append([(d,c,from_stage,t),(d,c,to_stage,t)])
    
    comm_group_node_ids = [[node_id_from_axes(coord) for coord in group] for group in comm_group_coords]
    return comm_group_node_ids


def permute_axes(d:int,c:int,p:int,t:int)->List[List[int]]:
    @dataclass
    class Axis:
        name:str = ""
        type:str = ""
        degree:int = 0
        values:List[int] = field(default_factory=list)

    def expand(name:str,p:int,P:int)->Axis:
        if p == -1:
            return Axis(name,"sweep",P,list(range(P)))
        elif p == -2:
            return Axis(name,"collect",P,list(range(P)))
        else:
            return Axis(name,"fixed",P,[p])

    dp_axis = expand("dp",d,DP)
    cp_axis = expand("cp",c,CP)
    pp_axis = expand("pp",p,PP)
    tp_axis = expand("tp",t,TP)

    axes = {ax.name:ax for ax in [dp_axis,cp_axis,pp_axis,tp_axis]}

    collect_axis = [ax for ax in axes.values() if ax.type == "collect"]
    assert len(collect_axis) == 1, f"Only one axis can be collect, found {len(collect_axis)}"

    permute_axes = [ax for ax in axes.values() if ax.type != "collect"]

    scrambled_dims = [ax.name for ax in permute_axes] + [collect_axis[0].name]

    scrambled_ordered_coords = list(product(*([ax.values for ax in permute_axes] + [collect_axis[0].values])))

    matrix_scrambled_coords = np.array(scrambled_ordered_coords)

    #Split into columns
    cols:Dict[str,np.ndarray] = {name:matrix_scrambled_coords[:,idx] for idx,name in enumerate(scrambled_dims)}

    # Form into new item based on desired ordering
    ordered_cols = [cols[name] for name in ["dp","cp","pp","tp"]]
    matrix_ordered_coords = np.column_stack(ordered_cols)

    correctly_shaped_matrix_coords = np.reshape(matrix_ordered_coords,[-1,collect_axis[0].degree,4])
    # print(correctly_shaped_matrix_coords)

    # for i in range(correctly_shaped_matrix_coords.shape[0]):
    #     for j in range(correctly_shaped_matrix_coords.shape[1]):
    #         d,c,p,t = correctly_shaped_matrix_coords[i,j]
    #         node_id = node_id_from_axes(d,c,p,t)
    #         print(f"{d},{c},{p},{t} -> {node_id}")
    
    npu_id_matrix = np.apply_along_axis(node_id_from_axes, -1, correctly_shaped_matrix_coords)    
    # print(npu_id_matrix.tolist())

    return npu_id_matrix.tolist()

def single_layer_forward_pass(layer_id,microbatch_id,prefetch_dep_node_id=None,prev_gather_barrier_id=None):
    #FSDP fetch is outside the scope of this function
    #Returns [pre_layer_sync, post_layer_sync, gather_barrier]; gather_barrier
    #is a SYNC node that fires once all of this layer's fsdp_all_gathers are
    #done (None when this layer has no gathers or FSDP_PREFETCH != "stage")
    #-- forward_pipeline_stage chains the next layer's gathers onto it.

    pipeline_stage_id = pipeline_stage_from_layer_id(layer_id,NUM_LAYERS)

    pre_layer_sync_node = Node(
        "SYNC",
        "PRE_LAYER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.pre_layer_sync",
        [],
        0,
        []
    )

    #If this is the first microbatch, then we need to fetch weights across fsdp
    fsdp_all_gather_nodes = []
    gather_barrier_node = None
    if microbatch_id == 0:
        fsdp_all_gather_comm_groups = permute_axes(-2,-1,pipeline_stage_id,-1)
        #What this layer's gathers wait for (see FSDP_PREFETCH):
        #- "layer": the previous layer's start (prefetch_dep_node_id) --
        #  bounded to exactly one layer ahead, matching
        #  llm_dense_full_pass.tex's PF_{p,m} pseudocode (gathers l+1's
        #  weights concurrently with F_{l,m}). The first layer of a stage has
        #  no earlier layer, so the caller leaves prefetch_dep_node_id unset
        #  and it falls back to this layer's own pre_layer_sync, which waits
        #  for the stage's input to arrive.
        #- "stage" + REUSE_FWD_FSDP: the previous layer's gathers finishing
        #  (prev_gather_barrier_id), and nothing at all for the stage's first
        #  layer -- the whole stage streams its weights in from step start.
        #- "stage" without REUSE_FWD_FSDP: same as "layer", except the first
        #  layer waits for nothing.
        if FSDP_PREFETCH == "layer":
            gather_deps = [prefetch_dep_node_id if prefetch_dep_node_id is not None else pre_layer_sync_node.id]
        elif REUSE_FWD_FSDP:
            gather_deps = [prev_gather_barrier_id] if prev_gather_barrier_id is not None else []
        else:
            gather_deps = [prefetch_dep_node_id] if prefetch_dep_node_id is not None else []
        for comm_group in fsdp_all_gather_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(fsdp_all_gather_comm_groups))]:
            all_gather = make_comm_node(
                "ALL_GATHER",
                f"mb{microbatch_id}.layer{layer_id}.fwd.fsdp_all_gather",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["fwd_fsdp_all_gather"],
                list(gather_deps),
                degree=DP
            )
            fsdp_all_gather_nodes.append(all_gather)
        if not gather_deps:
            _STEP_START_GATHERS.extend(fsdp_all_gather_nodes)
        if FSDP_PREFETCH == "stage" and REUSE_FWD_FSDP:
            #One barrier per layer (rather than every next-layer gather
            #depending on every gather here) keeps the stage's gathers in
            #layer order across all of its DP rings with 2*G edges per layer
            #instead of G*G.
            gather_barrier_node = Node(
                "SYNC",
                "BARRIER",
                f"mb{microbatch_id}.layer{layer_id}.fwd.fsdp_gather_done",
                [],
                0,
                [node.id for node in fsdp_all_gather_nodes]
            )

    #For mb==0, fsdp_all_gather_nodes alone isn't enough: since the prefetch
    #change, they depend on the PREVIOUS layer's start (for overlap), not this
    #layer's own turn -- so without pre_layer_sync_node here too, this layer's
    #compute would only wait for its weights to arrive, not for the previous
    #layer (same physical NPU) to actually finish. pre_layer_sync_node already
    #transitively requires that (see the caller's per-layer chaining), so
    #adding it back here is what makes this layer's compute wait for both
    #"weights ready" and "NPU free" instead of just the former.
    post_fsdp_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_fsdp_all_gather",
        [],
        0,
        ([node.id for node in fsdp_all_gather_nodes] + [pre_layer_sync_node.id]) if microbatch_id == 0 else [pre_layer_sync_node.id]
    )

    # Sequence-parallel: X rests sharded across TP ([M,S/cp/tp,D], same shard
    # the residual stream carries between layers) and is gathered back to
    # [M,S/cp,D] only for the span the (replicated-input) column-parallel
    # kvq_projections matmuls actually need it -- mirrors
    # ColumnParallelLinear's "Shard(0) -> Replicate" input redistribution.
    # One TP group per (dp, cp) pair in this stage -- the same TP
    # communicator every TP all-gather and reduce-scatter in this layer uses.
    tp_comm_groups = permute_axes(-1,-1, pipeline_stage_id,-2)
    tp_all_gather_x_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_x = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.fwd.tp_all_gather.x",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_x"],
            # Gathering activations needs no weights, so this waits only for
            # the layer's turn, not for the FSDP weight gather -- the two
            # (TP vs DP groups) can run at the same time; kvq_projections
            # below waits for both.
            [pre_layer_sync_node.id],
            degree=TP
        )
        tp_all_gather_x_nodes.append(all_gather_x)

    tp_all_gather_x_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_tp_all_gather.x",
        [],
        0,
        [node.id for node in tp_all_gather_x_nodes]
    )

    kvq_projections = [[
        MatMul("X@W_k",[M,S/cp,D],[D,H_k/tp,D_h],[D],[M,S/cp,H_k/tp,D_h]),
        MatMul("X@W_v",[M,S/cp,D],[D,H_k/tp,D_h],[D],[M,S/cp,H_k/tp,D_h]),
        MatMul("X@W_q",[M,S/cp,D],[D,H_q/tp,D_h],[D],[M,S/cp,H_q/tp,D_h])
    ]]

    comp_kvq_projection_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.fwd.kvq_projections",
        [tp_all_gather_x_sync_node.id, post_fsdp_sync_node.id],
        kvq_projections
    )

    #If we are doing all gather across CP and for a fixed PP, then there will be an equivalent all gather across each TP and DP.
    #So there are a total of DP*TP all gather operations across CP for each layer and microbatch. 
    #We can get the comm groups for each of these all gather operations by permuting the axes
    cp_all_gather_comm_groups = permute_axes(-1,-2,pipeline_stage_id,-1)
    cp_all_gather_nodes = []
    for comm_group in cp_all_gather_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(cp_all_gather_comm_groups))]:
        #All gather K and V across CP in one call -- same comm group, same
        #shape (H_k, D_h) for both, so there's nothing distinguishing them as
        #separate collectives.
        all_gather_kv = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.fwd.cp_all_gather.kv",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_cp_all_gather_kv"],
            [comp_kvq_projection_node.id],
            degree=CP
        )
        cp_all_gather_nodes.append(all_gather_kv)

    cp_all_gather_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_cp_all_gather",
        [],
        0,
        [node.id for node in cp_all_gather_nodes]
    )

    comp_attn_score_output_projection = [
        [MatMul("Q@K",[M,S/cp,H_q/tp,D_h],[M,S,H_k/tp,D_h],[D_h],[M,H_q/tp,S/cp,S],flops_override=ATTN_CORE_FLOPS)],
        [MatMul("S@V",[M,H_q/tp,S/cp,S],[M,S,H_k/tp,D_h],[S],[M,S/cp,H_q/tp,D_h],flops_override=ATTN_CORE_FLOPS)],
        [MatMul("A@W_oA",[M,S/cp,H_q/tp,D_h],[H_q/tp,D_h,D],[H_q/tp,D_h],[M,S/cp,D])]
    ]

    comp_attn_score_output_projection_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.fwd.attn_score_output_projection",
        [cp_all_gather_sync_node.id],
        comp_attn_score_output_projection
    )

    # With sequence parallelism, the attention output projection's TP combine
    # is "Partial -> Shard(0)" -- a reduce-scatter straight into RA's resting
    # sequence-sharded layout -- instead of "Partial -> Invariant" (a plain
    # all-reduce to a replicated result). Same total bytes moved as the old
    # all-reduce (reduce-scatter here + the matching all-gather below cost
    # the same combined (tp-1)/tp + (tp-1)/tp as one 2*(tp-1)/tp all-reduce),
    # just reshaped to match RowParallelLinear's SP boundary.
    tp_reduce_scatter_attn_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        reduce_scatter_attn = make_comm_node(
            "REDUCE_SCATTER",
            f"mb{microbatch_id}.layer{layer_id}.fwd.tp_reduce_scatter.attn",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_reduce_scatter_attn"],
            [comp_attn_score_output_projection_node.id],
            degree=TP
        )
        tp_reduce_scatter_attn_nodes.append(reduce_scatter_attn)

    tp_reduce_scatter_attn_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_tp_reduce_scatter.attn",
        [],
        0,
        [node.id for node in tp_reduce_scatter_attn_nodes]
    )

    # RA (now sequence-sharded, straight out of the reduce-scatter above plus
    # the residual add) is gathered back to [M,S/cp,D] for FFN's
    # (replicated-input) column-parallel up-projections, same pattern as X's
    # gather before kvq_projections.
    tp_all_gather_ra_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_ra = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.fwd.tp_all_gather.ra",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_ra"],
            [tp_reduce_scatter_attn_sync_node.id],
            degree=TP
        )
        tp_all_gather_ra_nodes.append(all_gather_ra)

    tp_all_gather_ra_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_tp_all_gather.ra",
        [],
        0,
        [node.id for node in tp_all_gather_ra_nodes]
    )

    comp_ffn = [
        [
            MatMul("X@W_1",[M,S/cp,D],[D,D_ff/tp],[D],[M,S/cp,D_ff/tp]),
            MatMul("X@W_2",[M,S/cp,D],[D,D_ff/tp],[D],[M,S/cp,D_ff/tp]),
        ],
        [MatMul("X@W_oF",[M,S/cp,D_ff/tp],[D_ff/tp,D],[D_ff/tp],[M,S/cp,D])]
    ]
    comp_ffn_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.fwd.ffn",
        [tp_all_gather_ra_sync_node.id],
        comp_ffn
    )

    tp_reduce_scatter_ffn_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        reduce_scatter_ffn = make_comm_node(
            "REDUCE_SCATTER",
            f"mb{microbatch_id}.layer{layer_id}.fwd.tp_reduce_scatter.ffn",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_reduce_scatter_ffn"],
            [comp_ffn_node.id],
            degree=TP
        )
        tp_reduce_scatter_ffn_nodes.append(reduce_scatter_ffn)

    post_layer_sync_node = Node(
        "SYNC",
        "POST_LAYER",
        f"mb{microbatch_id}.layer{layer_id}.fwd.post_layer_sync",
        [],
        0,
        [node.id for node in tp_reduce_scatter_ffn_nodes]
    )

    return [pre_layer_sync_node,post_layer_sync_node,gather_barrier_node]

def single_layer_recompute(layer_id, microbatch_id, pipeline_stage_id, segment, dep_id, weights_dep_id=None):
    """Regenerates ONE of the two groups of forward tensors activation
    checkpointing dropped, as a fresh second occurrence of just the forward
    ops that produce it -- not a full copy of forward's compute, since
    backward doesn't need everything forward produced:

    segment="ffn": regenerates F1/F2 (comp_ffn's X@W_1, X@W_2 matmuls) --
    what comp_ffn_dgrad reads. Excludes the down-projection (X@W_oF ->
    F_o); the FFN backward never reads F_o.

    segment="attn": regenerates K/V/Q/K_hat/V_hat/S/A (kvq_projection, a
    REAL cp_all_gather -- regenerating K_hat/V_hat means re-doing the actual
    CP network transfer, not just local compute -- and the score/attn
    matmuls) -- what comp_attn_backward reads. Excludes the output
    projection (A@W_oA -> A_o); comp_attn_backward never reads A_o.

    dep_id is the single dependency this segment chains onto. The caller is
    responsible for making it whatever this layer's backward has reached by
    the point this segment's own first consumer needs it (ffn: right after
    this layer's backward starts; attn: after the ffn-backward chain,
    matching comp_attn_backward's own current entry point) -- this segment
    runs on the same physical NPU as the rest of this layer's backward, so
    it must be ordered into that SAME single-NPU sequential chain rather
    than independently rooted in a way the simulator could treat as
    runnable concurrently with the rest of backward.

    weights_dep_id, if given, is an extra dependency of the segment's first
    matmul only (e.g. the backward FSDP weight gather): the segment's leading
    TP all-gather moves activations, not weights, so it needn't wait for it.

    Returns the last node's id, for the caller to point its real backward
    matmul's dep at instead of depending on dep_id directly.
    """
    tp_comm_groups = permute_axes(-1,-1, pipeline_stage_id,-2)

    if segment == "ffn":
        # RA's gathered (full [M,S/cp,D]) form isn't kept resident once
        # forward's own FFN matmuls are done with it -- same checkpointing
        # tradeoff as K_hat/V_hat/S/A below, just extended to RA's SP gather.
        # Re-gather it here, same as single_layer_forward_pass's own
        # tp_all_gather.ra, before replaying the up-projections.
        tp_all_gather_ra_nodes = []
        for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
            all_gather_ra = make_comm_node(
                "ALL_GATHER",
                f"mb{microbatch_id}.layer{layer_id}.recomp.tp_all_gather.ra",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_ra"],
                [dep_id],
                degree=TP
            )
            tp_all_gather_ra_nodes.append(all_gather_ra)

        tp_all_gather_ra_sync_node = Node(
            "SYNC",
            "BARRIER",
            f"mb{microbatch_id}.layer{layer_id}.recomp.post_tp_all_gather.ra",
            [],
            0,
            [node.id for node in tp_all_gather_ra_nodes]
        )

        recompute_ffn = [[
            MatMul("X@W_1",[M,S/cp,D],[D,D_ff/tp],[D],[M,S/cp,D_ff/tp]),
            MatMul("X@W_2",[M,S/cp,D],[D,D_ff/tp],[D],[M,S/cp,D_ff/tp]),
        ]]
        recompute_ffn_node = make_comp_node(
            "MATMUL",
            f"mb{microbatch_id}.layer{layer_id}.recomp.recompute_ffn",
            [tp_all_gather_ra_sync_node.id] + ([weights_dep_id] if weights_dep_id is not None else []),
            recompute_ffn
        )
        return recompute_ffn_node.id

    elif segment == "attn":
        # Same re-gather, for X, before replaying kvq_projections.
        tp_all_gather_x_nodes = []
        for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
            all_gather_x = make_comm_node(
                "ALL_GATHER",
                f"mb{microbatch_id}.layer{layer_id}.recomp.tp_all_gather.x",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_x"],
                [dep_id],
                degree=TP
            )
            tp_all_gather_x_nodes.append(all_gather_x)

        tp_all_gather_x_sync_node = Node(
            "SYNC",
            "BARRIER",
            f"mb{microbatch_id}.layer{layer_id}.recomp.post_tp_all_gather.x",
            [],
            0,
            [node.id for node in tp_all_gather_x_nodes]
        )

        recompute_kvq = [[
            MatMul("X@W_k",[M,S/cp,D],[D,H_k/tp,D_h],[D],[M,S/cp,H_k/tp,D_h]),
            MatMul("X@W_v",[M,S/cp,D],[D,H_k/tp,D_h],[D],[M,S/cp,H_k/tp,D_h]),
            MatMul("X@W_q",[M,S/cp,D],[D,H_q/tp,D_h],[D],[M,S/cp,H_q/tp,D_h])
        ]]
        recompute_kvq_node = make_comp_node(
            "MATMUL",
            f"mb{microbatch_id}.layer{layer_id}.recomp.recompute_kvq_projection",
            [tp_all_gather_x_sync_node.id],
            recompute_kvq
        )

        cp_all_gather_comm_groups = permute_axes(-1,-2,pipeline_stage_id,-1)
        recompute_cp_all_gather_nodes = []
        for comm_group in cp_all_gather_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(cp_all_gather_comm_groups))]:
            all_gather_kv = make_comm_node(
                "ALL_GATHER",
                f"mb{microbatch_id}.layer{layer_id}.recomp.recompute_cp_all_gather.kv",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["fwd_cp_all_gather_kv"],
                [recompute_kvq_node.id],
                degree=CP
            )
            recompute_cp_all_gather_nodes.append(all_gather_kv)

        recompute_cp_all_gather_sync_node = Node(
            "SYNC",
            "BARRIER",
            f"mb{microbatch_id}.layer{layer_id}.recomp.recompute_post_cp_all_gather",
            [],
            0,
            [node.id for node in recompute_cp_all_gather_nodes]
        )

        recompute_score_attn = [
            [MatMul("Q@K",[M,S/cp,H_q/tp,D_h],[M,S,H_k/tp,D_h],[D_h],[M,H_q/tp,S/cp,S],flops_override=ATTN_CORE_FLOPS)],
            [MatMul("S@V",[M,H_q/tp,S/cp,S],[M,S,H_k/tp,D_h],[S],[M,S/cp,H_q/tp,D_h],flops_override=ATTN_CORE_FLOPS)],
        ]
        recompute_attn_node = make_comp_node(
            "MATMUL",
            f"mb{microbatch_id}.layer{layer_id}.recomp.recompute_attn_score",
            [recompute_cp_all_gather_sync_node.id],
            recompute_score_attn
        )
        return recompute_attn_node.id

    else:
        raise ValueError(f"Unknown recompute segment: {segment!r}")

def single_layer_backward_pass(layer_id,microbatch_id,prefetch_dep_node_id=None):
    #FSDP reduce scatter is outside the scope of this function
    pipeline_stage_id = pipeline_stage_from_layer_id(layer_id,NUM_LAYERS)
    tp_comm_groups = permute_axes(-1,-1, pipeline_stage_id,-2)

    pre_layer_sync_node = Node(
        "SYNC",
        "PRE_LAYER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.pre_layer_sync",
        [],
        0,
        []
    )

    #If weights aren't assumed to still be resident from the forward pass
    #(REUSE_FWD_FSDP=False), the first microbatch to reach backward on this
    #stage needs to re-fetch them before any backward matmul can run -- same
    #mb_id==0 gate as forward's own fetch, since 1F1B preserves microbatch
    #ordering: mb 0 is always the first to reach both forward AND backward on
    #any given stage (see get_pp_1f1b_schedule).
    #Prefetch: gather THIS layer's weights while the layer BEFORE it in
    #backward order (the next-higher layer id, processed first) is still
    #computing, instead of waiting for this layer's own pre_layer_sync --
    #same bounded-one-layer-ahead prefetch forward's fsdp_all_gather already
    #does (see single_layer_forward_pass), just mirrored for backward's
    #re-fetch. The last layer of a stage to reach backward has no earlier
    #(in backward order) layer to overlap with, so the caller leaves
    #prefetch_dep_node_id unset and it falls back to this layer's own
    #pre_layer_sync, same as before this change.
    bwd_fsdp_all_gather_nodes = []
    if not REUSE_FWD_FSDP and microbatch_id == 0:
        bwd_fsdp_all_gather_comm_groups = permute_axes(-2,-1,pipeline_stage_id,-1)
        gather_dep_id = prefetch_dep_node_id if prefetch_dep_node_id is not None else pre_layer_sync_node.id
        for comm_group in bwd_fsdp_all_gather_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(bwd_fsdp_all_gather_comm_groups))]:
            all_gather = make_comm_node(
                "ALL_GATHER",
                f"mb{microbatch_id}.layer{layer_id}.bwd.fsdp_all_gather",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["fwd_fsdp_all_gather"],
                [gather_dep_id],
                degree=DP
            )
            bwd_fsdp_all_gather_nodes.append(all_gather)

    post_fsdp_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_fsdp_all_gather",
        [],
        0,
        ([node.id for node in bwd_fsdp_all_gather_nodes] + [pre_layer_sync_node.id]) if bwd_fsdp_all_gather_nodes else [pre_layer_sync_node.id]
    )

    # dF_o (=dLoss) is the layer's backward input. The FFN backward is split
    # into a dgrad node and a wgrad node, in Megatron's order:
    # - dgrad, stage 1: the down-projection (RowParallelLinear, whose input
    #   isn't gathered) computes its dgrad dF and its wgrad dW_oF back to
    #   back, both from dF_o alone. The elementwise dF_1=dF*F_2, dF_2=dF*F_1
    #   (not matmuls, not modeled) gate stage 2: the two dRA_partial terms,
    #   whose sum (unmodeled) feeds tp_reduce_scatter.ffn.
    # - wgrad: dW_1/dW_2 of the up-projections (ColumnParallelLinear). They
    #   need RA gathered across TP and feed only the end-of-step gradient
    #   sync, so they run after dgrad while tp_reduce_scatter.ffn is in
    #   flight -- ColumnParallelLinear's backward launches its dgrad
    #   reduce-scatter before computing wgrad.
    comp_ffn_dgrad = [
        [
            MatMul("dFo@WoF",[M,S/cp,D],[D_ff/tp,D],[D],[M,S/cp,D_ff/tp]),
            MatMul("F@dFo",[M,S/cp,D_ff/tp],[M,S/cp,D],[M,S/cp],[D_ff/tp,D]),
        ],
        [
            MatMul("dF1@W1",[M,S/cp,D_ff/tp],[D,D_ff/tp],[D_ff/tp],[M,S/cp,D]),
            MatMul("dF2@W2",[M,S/cp,D_ff/tp],[D,D_ff/tp],[D_ff/tp],[M,S/cp,D]),
        ]
    ]
    comp_ffn_wgrad = [[
        MatMul("RA@dF1",[M,S/cp,D],[M,S/cp,D_ff/tp],[M,S/cp],[D,D_ff/tp]),
        MatMul("RA@dF2",[M,S/cp,D],[M,S/cp,D_ff/tp],[M,S/cp],[D,D_ff/tp]),
    ]]
    # The TP all-gathers below (and recompute's RA gather) move activations
    # and gradients, not weights, and need nothing recompute produces (dF_o
    # is the incoming gradient; RA was kept, only F1/F2 are regenerated), so
    # they only wait for this layer's turn (pre_layer_sync). The dgrad matmul
    # waits for the dF_o gather, for the FSDP weight gather (post_fsdp_sync)
    # and, with recompute, for the regenerated F1/F2.
    ffn_dgrad_deps = [post_fsdp_sync_node.id]
    if RECOMPUTE_ACTIVATIONS:
        ffn_dgrad_deps.append(single_layer_recompute(layer_id, microbatch_id, pipeline_stage_id, "ffn", pre_layer_sync_node.id,
                                                        weights_dep_id=post_fsdp_sync_node.id))

    # dF_o arrives sequence-sharded (RowParallelLinear's reduce-scatter in
    # the forward -- or, before this backward pass even starts, whatever
    # later layer's dRA_residual/d_hat_F_o produced it -- never replicated
    # under SP), but dgrad ("dFo@WoF") and wgrad ("F@dFo") both need the full
    # [M,S/cp,D] gathered across TP first -- RowParallelLinear's backward
    # dual of its own forward reduce-scatter. Unlike X/RA's gather, this one
    # isn't gated on RECOMPUTE_ACTIVATIONS: dF_o is a fresh gradient every
    # microbatch, not a dropped-and-regenerable forward activation.
    tp_all_gather_dF_o_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_dF_o = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_all_gather.dF_o",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["bwd_tp_all_gather_dF_o"],
            [pre_layer_sync_node.id],
            degree=TP
        )
        tp_all_gather_dF_o_nodes.append(all_gather_dF_o)

    # comp_ffn_wgrad's matmuls ("RA@dF1"/"RA@dF2") separately need
    # RA gathered too -- this is a second, independent fresh gather (not a
    # reuse of single_layer_recompute's own RA gather, if that ran: this one
    # happens later, at a different point in the dependency chain, and the
    # Node graph has no notion of a buffer staying resident across that gap
    # to borrow from instead).
    tp_all_gather_ra_wgrad_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_ra_wgrad = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_all_gather.ra_wgrad",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_ra"],
            [pre_layer_sync_node.id],
            degree=TP
        )
        tp_all_gather_ra_wgrad_nodes.append(all_gather_ra_wgrad)

    tp_all_gather_dF_o_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_all_gather.dF_o",
        [],
        0,
        [node.id for node in tp_all_gather_dF_o_nodes]
    )
    tp_all_gather_ra_wgrad_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_all_gather.ra_wgrad",
        [],
        0,
        [node.id for node in tp_all_gather_ra_wgrad_nodes]
    )

    comp_ffn_dgrad_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.bwd.ffn_dgrad",
        [tp_all_gather_dF_o_sync_node.id] + ffn_dgrad_deps,
        comp_ffn_dgrad
    )
    # Runs right after dgrad on the same NPU. The simulator has no per-NPU
    # compute queue, so the edge to comp_ffn_dgrad_node is what keeps the
    # two from overlapping.
    comp_ffn_wgrad_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.bwd.ffn_wgrad",
        [comp_ffn_dgrad_node.id, tp_all_gather_ra_wgrad_sync_node.id],
        comp_ffn_wgrad
    )

    # dRA_FFN's TP combine is "Partial -> Shard(0)" under SP -- a
    # reduce-scatter straight into dRA's sequence-sharded layout -- instead
    # of "Partial -> Invariant" (all-reduce to a replicated dRA_FFN). Same
    # combined bytes as the old all-reduce, split across this and the gather
    # above, mirroring the forward attn/ffn reduce-scatter change.
    tp_reduce_scatter_ffn_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        reduce_scatter_ffn = make_comm_node(
            "REDUCE_SCATTER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_reduce_scatter.ffn",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["bwd_tp_reduce_scatter_ffn"],
            # dgrad only, not wgrad. Megatron's ColumnParallelLinear backward
            # also waits for its input (RA) gather before launching this.
            [comp_ffn_dgrad_node.id, tp_all_gather_ra_wgrad_sync_node.id],
            degree=TP
        )
        tp_reduce_scatter_ffn_nodes.append(reduce_scatter_ffn)

    tp_reduce_scatter_ffn_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_reduce_scatter.ffn",
        [],
        0,
        [node.id for node in tp_reduce_scatter_ffn_nodes]
    )

    # dA_o (=dRA, post tp_reduce_scatter.ffn + the unmodeled residual add) is this
    # block's input. Stage 1 (dA, dW_oA) both depend only on dA_o -- parallel.
    # Stage 2 (dS, dV_hat) both depend only on dA (from stage 1) -- parallel;
    # dW_oA doesn't feed either, it's a GradSync output. Stage 3 (dQ, dK_hat)
    # both depend only on dS (from stage 2) -- parallel; dV_hat doesn't feed
    # either, it heads straight to cp_reduce_scatter.kv.
    # dW_oA ("A@dAo") is a weight gradient but stays here rather than in a
    # separate wgrad node: the output projection is a RowParallelLinear (no
    # input gather), and Megatron computes its wgrad right after its dgrad,
    # before the core attention backward.
    comp_attn_backward = [
        [
            MatMul("dAo@WoA",[M,S/cp,D],[H_q/tp,D_h,D],[D],[M,S/cp,H_q/tp,D_h]),
            MatMul("A@dAo",[M,S/cp,H_q/tp,D_h],[M,S/cp,D],[M,S/cp],[H_q/tp,D_h,D]),
        ],
        [
            MatMul("dA@Vhat",[M,S/cp,H_q/tp,D_h],[M,S,H_k/tp,D_h],[D_h],[M,H_q/tp,S/cp,S],flops_override=ATTN_CORE_FLOPS),
            MatMul("S@dA",[M,H_q/tp,S/cp,S],[M,S/cp,H_q/tp,D_h],[S/cp],[M,S,H_k/tp,D_h],flops_override=ATTN_CORE_FLOPS),
        ],
        [
            MatMul("dS@Khat",[M,H_q/tp,S/cp,S],[M,S,H_k/tp,D_h],[S],[M,S/cp,H_q/tp,D_h],flops_override=ATTN_CORE_FLOPS),
            MatMul("dS@Q",[M,H_q/tp,S/cp,S],[M,S/cp,H_q/tp,D_h],[S/cp],[M,S,H_k/tp,D_h],flops_override=ATTN_CORE_FLOPS),
        ]
    ]
    # dA_o is ready once the FFN backward's reduce-scatter is done, so its
    # gather below waits for nothing else. The attention backward matmul
    # waits for that gather, for the FFN wgrad matmul (same NPU, so its
    # compute must come after), and, with recompute, for the attention
    # recompute. The recompute starts where Megatron's attention backward
    # does: after the FFN reduce-scatter has been waited on and the FFN wgrad
    # is done.
    attn_backward_deps = [comp_ffn_wgrad_node.id]
    if RECOMPUTE_ACTIVATIONS:
        ffn_backward_done_node = Node(
            "SYNC",
            "BARRIER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.post_ffn_backward",
            [],
            0,
            [tp_reduce_scatter_ffn_sync_node.id, comp_ffn_wgrad_node.id]
        )
        attn_backward_deps.append(single_layer_recompute(layer_id, microbatch_id, pipeline_stage_id, "attn", ffn_backward_done_node.id))

    # dA_o arrives sequence-sharded for the same reason dF_o does above;
    # dgrad ("dAo@WoA") and wgrad ("A@dAo") both need it gathered across TP
    # first, unconditionally (same reasoning as dF_o's gather).
    tp_all_gather_dA_o_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_dA_o = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_all_gather.dA_o",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["bwd_tp_all_gather_dA_o"],
            [tp_reduce_scatter_ffn_sync_node.id],
            degree=TP
        )
        tp_all_gather_dA_o_nodes.append(all_gather_dA_o)

    tp_all_gather_dA_o_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_all_gather.dA_o",
        [],
        0,
        [node.id for node in tp_all_gather_dA_o_nodes]
    )

    comp_attn_backward_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.bwd.attn_score_output_projection",
        [tp_all_gather_dA_o_sync_node.id] + attn_backward_deps,
        comp_attn_backward
    )

    cp_reduce_scatter_comm_groups = permute_axes(-1,-2,pipeline_stage_from_layer_id(layer_id,NUM_LAYERS),-1)
    cp_reduce_scatter_nodes = []
    for comm_group in cp_reduce_scatter_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(cp_reduce_scatter_comm_groups))]:
        reduce_scatter_kv = make_comm_node(
            "REDUCE_SCATTER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.cp_reduce_scatter.kv",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["bwd_cp_reduce_scatter_kv"],
            [comp_attn_backward_node.id],
            degree=CP
        )
        cp_reduce_scatter_nodes.append(reduce_scatter_kv)

    cp_reduce_scatter_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_cp_reduce_scatter",
        [],
        0,
        [node.id for node in cp_reduce_scatter_nodes]
    )

    # dK, dV (post cp_reduce_scatter) and dQ (transitively ready too, via
    # comp_attn_backward as an ancestor of cp_reduce_scatter_sync_node) are
    # all available here. The QKV projection backward (ColumnParallelLinear)
    # is split like the FFN's up-projections, in Megatron's order: launch the
    # X gather, compute dgrad (the three dX_partial terms) meanwhile, wait for
    # the gather, launch the dX reduce-scatter, then compute wgrad (the three
    # weight grads) while that reduce-scatter is in flight.
    # comp_kvq_wgrad's matmuls ("X@dK"/"X@dV"/"X@dQ") need X gathered -- an
    # independent fresh gather, same reasoning as comp_ffn_wgrad's RA gather
    # above (a later point in the chain than single_layer_recompute's own X
    # gather, if that ran).
    tp_all_gather_x_wgrad_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:
        all_gather_x_wgrad = make_comm_node(
            "ALL_GATHER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_all_gather.x_wgrad",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_x"],
            [cp_reduce_scatter_sync_node.id],
            degree=TP
        )
        tp_all_gather_x_wgrad_nodes.append(all_gather_x_wgrad)

    tp_all_gather_x_wgrad_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_all_gather.x_wgrad",
        [],
        0,
        [node.id for node in tp_all_gather_x_wgrad_nodes]
    )

    comp_kvq_dgrad = [[
        MatMul("dK@Wk",[M,S/cp,H_k/tp,D_h],[D,H_k/tp,D_h],[H_k/tp,D_h],[M,S/cp,D]),
        MatMul("dV@Wv",[M,S/cp,H_k/tp,D_h],[D,H_k/tp,D_h],[H_k/tp,D_h],[M,S/cp,D]),
        MatMul("dQ@Wq",[M,S/cp,H_q/tp,D_h],[D,H_q/tp,D_h],[H_q/tp,D_h],[M,S/cp,D]),
    ]]
    comp_kvq_wgrad = [[
        MatMul("X@dK",[M,S/cp,D],[M,S/cp,H_k/tp,D_h],[M,S/cp],[D,H_k/tp,D_h]),
        MatMul("X@dV",[M,S/cp,D],[M,S/cp,H_k/tp,D_h],[M,S/cp],[D,H_k/tp,D_h]),
        MatMul("X@dQ",[M,S/cp,D],[M,S/cp,H_q/tp,D_h],[M,S/cp],[D,H_q/tp,D_h]),
    ]]
    comp_kvq_dgrad_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.bwd.kvq_dgrad",
        [cp_reduce_scatter_sync_node.id],
        comp_kvq_dgrad
    )
    # After dgrad on the same NPU (see comp_ffn_wgrad_node).
    comp_kvq_wgrad_node = make_comp_node(
        "MATMUL",
        f"mb{microbatch_id}.layer{layer_id}.bwd.kvq_wgrad",
        [comp_kvq_dgrad_node.id, tp_all_gather_x_wgrad_sync_node.id],
        comp_kvq_wgrad
    )

    # dX_attn's TP combine is "Partial -> Shard(0)" under SP, mirroring the
    # forward/ffn-backward reduce-scatter changes above.
    tp_reduce_scatter_attn_nodes = []
    for comm_group in tp_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(tp_comm_groups))]:

        reduce_scatter_attn = make_comm_node(
            "REDUCE_SCATTER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.tp_reduce_scatter.attn",
            comm_group,
            RESOLVED_SHARDING_FORMULAS["bwd_tp_reduce_scatter_attn"],
            # dgrad only, not wgrad; plus the X gather, as for the FFN.
            [comp_kvq_dgrad_node.id, tp_all_gather_x_wgrad_sync_node.id],
            degree=TP
        )
        tp_reduce_scatter_attn_nodes.append(reduce_scatter_attn)

    tp_reduce_scatter_attn_sync_node = Node(
        "SYNC",
        "BARRIER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_tp_reduce_scatter.attn",
        [],
        0,
        [node.id for node in tp_reduce_scatter_attn_nodes]
    )

    #If this is the last microbatch, then current gradients are dp,cp sharded
    #I'm assuming FSDP is only across DP. So we will need to do reduce_scatter across DP followed by all_reduce across CP

    num_microbatches = NUM_MICROBATCHES
    grad_dp_reduce_scatter_nodes = []
    grad_cp_all_reduce_nodes = []
    if microbatch_id == num_microbatches - 1:

        grad_dp_reduce_scatter_comm_groups = permute_axes(-2,-1,pipeline_stage_from_layer_id(layer_id,NUM_LAYERS),-1)
        for comm_group in grad_dp_reduce_scatter_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(grad_dp_reduce_scatter_comm_groups))]:
            grad_reduce_scatter = make_comm_node(
                "REDUCE_SCATTER",
                f"mb{microbatch_id}.layer{layer_id}.bwd.grad_dp_reduce_scatter",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["bwd_fsdp_reduce_scatter"],
                # All of this layer's weight gradients are done once the
                # last wgrad matmul is (the earlier ones precede it in the
                # compute chain); the dX reduce-scatter isn't needed.
                [comp_kvq_wgrad_node.id],
                degree=DP
            )
            grad_dp_reduce_scatter_nodes.append(grad_reduce_scatter)

        grad_dp_reduce_scatter_sync_node = Node(
            "SYNC",
            "BARRIER",
            f"mb{microbatch_id}.layer{layer_id}.bwd.post_grad_dp_reduce_scatter",
            [],
            0,
            [node.id for node in grad_dp_reduce_scatter_nodes]
        )

        grad_cp_all_reduce_comm_groups = permute_axes(-1,-2,pipeline_stage_from_layer_id(layer_id,NUM_LAYERS),-1)
        for comm_group in grad_cp_all_reduce_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(grad_cp_all_reduce_comm_groups))]:
            grad_all_reduce = make_comm_node(
                "ALL_REDUCE",
                f"mb{microbatch_id}.layer{layer_id}.bwd.grad_cp_all_reduce",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["bwd_cp_all_reduce"],
                [grad_dp_reduce_scatter_sync_node.id],
                degree=CP
            )
            grad_cp_all_reduce_nodes.append(grad_all_reduce)

    # grad_dp_reduce_scatter/grad_cp_all_reduce (last microbatch only) are
    # deliberately NOT a dependency of post_layer_sync: they're weight-
    # gradient syncs that only need to finish by the end of this whole
    # simulated step (nothing here models an optimizer step consuming them),
    # not before the next layer's backward can start -- same as real FSDP2,
    # which runs reduce-scatter on a separate stream overlapping with
    # backward compute of earlier (in backward order) layers instead of
    # blocking on it. They still get scheduled as their own nodes and still
    # count toward the simulated finish time (simulate() schedules every
    # node in the graph and runs until all of them complete) -- this just
    # stops them from gating anything downstream.
    # The layer is done when both its dX reduce-scatter and its last wgrad
    # matmul are; waiting on the wgrad keeps the next layer's compute from
    # overlapping it on the same NPU.
    post_layer_sync_node = Node(
        "SYNC",
        "POST_LAYER",
        f"mb{microbatch_id}.layer{layer_id}.bwd.post_layer_sync",
        [],
        0,
        [tp_reduce_scatter_attn_sync_node.id, comp_kvq_wgrad_node.id]
    )

    return [pre_layer_sync_node,post_layer_sync_node]

def forward_pipeline_stage(layer_ids,pipeline_stage_id,microbatch_id):
    # print(f"Received layer_ids for forward pass({pipeline_stage_id}): {layer_ids}")
    layers = []
    L = len(layer_ids)
    prefetch_dep_node_id = None
    gather_barrier_id = None
    for layer_id in layer_ids:
        layer_nodes = single_layer_forward_pass(layer_id,microbatch_id,prefetch_dep_node_id,gather_barrier_id)
        layers.append(layer_nodes)
        #Next layer's fsdp_all_gather prefetches against THIS layer's start
        #(FSDP_PREFETCH "layer", or "stage" without REUSE_FWD_FSDP), or
        #against THIS layer's gathers finishing ("stage" with REUSE_FWD_FSDP)
        #-- single_layer_forward_pass picks which.
        prefetch_dep_node_id = layer_nodes[0].id
        gather_barrier_id = layer_nodes[2].id if layer_nodes[2] is not None else None

    #Add a pre pipeline sync
    pre_pipeline_sync_node = Node(
        "SYNC",
        "PRE_PIPELINE",
        f"mb{microbatch_id}.pipeline_stage{pipeline_stage_id}.fwd.pre_pipeline_sync",
        [],
        0,
        []
    )

    #Connect first layers pre_layer_sync to pre_pipeline_sync
    layers[0][0].deps.append(pre_pipeline_sync_node.id)

    #mb0's stage-0 pre_pipeline_sync is the step's single root; any "stage"
    #prefetch gathers created so far (this stage's included) start from it.
    global STEP_START_NODE_ID
    if microbatch_id == 0 and pipeline_stage_id == 0:
        STEP_START_NODE_ID = pre_pipeline_sync_node.id
    if STEP_START_NODE_ID is not None:
        for gather in _STEP_START_GATHERS:
            gather.deps.append(STEP_START_NODE_ID)
        _STEP_START_GATHERS.clear()

    #Wire the layers together by connecting this layers pre_layer_sync to previous layers post_layer_sync
    #For example, connect layer 14's pre_layer_sync to layer 15's post_layer_sync
    for layer_id in layer_ids[1:]:
        # print(f"L;{layer_id}/{layer_id%L} -> L-1;{layer_id-1}/{layer_id%L-1}")
        layers[layer_id%L][0].deps.append(layers[layer_id%L-1][1].id)

    post_pipeline_sync_node = Node(
        "SYNC",
        "POST_PIPELINE",
        f"mb{microbatch_id}.pipeline_stage{pipeline_stage_id}.fwd.post_pipeline_sync",
        [],
        0,
        [layers[-1][1].id]
    )

    return pre_pipeline_sync_node, post_pipeline_sync_node

def backward_pipeline_stage(layer_ids,pipeline_stage_id,microbatch_id):
    #I am expecting layer ids to already be in reverse order like [15,14,13,12]
    # print(f"Received layer_ids for backward pass({pipeline_stage_id}): {layer_ids}")
    layers = []
    L=len(layer_ids)
    prefetch_dep_node_id = None
    for layer_id in layer_ids:
        layer_nodes = single_layer_backward_pass(layer_id,microbatch_id,prefetch_dep_node_id)
        layers.append(layer_nodes)
        #Next layer's (in backward order) bwd fsdp_all_gather prefetches
        #against THIS layer's start.
        prefetch_dep_node_id = layer_nodes[0].id

    #Add a pre pipeline sync
    pre_pipeline_sync_node = Node(
        "SYNC",
        "PRE_PIPELINE",
        f"mb{microbatch_id}.pipeline_stage{pipeline_stage_id}.bwd.pre_pipeline_sync",
        [],
        0,
        []
    )

    #Connect first layers pre_layer_sync to pre_pipeline_sync
    layers[0][0].deps.append(pre_pipeline_sync_node.id)

    #Chain the layers: each layer's pre_layer_sync ([0]) depends on the
    #previous layer's post_layer_sync ([1])
    for layer_id in layer_ids[1:]:
        # print(f"L;{layer_id+1}/{layer_id%L+1} -> L;{layer_id}/{layer_id%L}")
        # print(f"Connecting layer {layer_id%L+1}'s post_layer_sync to layer {layer_id%L}'s pre_layer_sync")
        layers[layer_id%L+1][0].deps.append(layers[layer_id%L][1].id)

    #Add a post pipeline sync
    post_pipeline_sync_node = Node(
        "SYNC",
        "POST_PIPELINE",
        f"mb{microbatch_id}.pipeline_stage{pipeline_stage_id}.bwd.post_pipeline_sync",
        [],
        0,
        [layers[-1][1].id]
    )

    return pre_pipeline_sync_node, post_pipeline_sync_node

def pipeline_pass_for_single_microbatch(microbatch_id,num_layers):
    print(f"Generating pipeline pass for microbatch {microbatch_id}")
    num_pipeline_stages = PP
    layers_per_stage = num_layers // num_pipeline_stages

    fwd_stages:Dict[int,Tuple[Node, Node]] = dict()
    for i in range(num_pipeline_stages):
        layer_ids = list(range(i*layers_per_stage, (i+1)*layers_per_stage))
        fwd_stages[i] = forward_pipeline_stage(layer_ids,i,microbatch_id)

    #Wire them up with SEND/RECV nodes
    for i in range(1,num_pipeline_stages):
        # Create SEND/RECV nodes. They will sit between the post_pipeline_sync of the previous stage and the pre_pipeline_sync of the current stage.
        pipeline_transfer_comm_groups = get_pp_transfer_comm_groups(i-1,i)
        fwd_send_recv_nodes = []
        for comm_group in pipeline_transfer_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(pipeline_transfer_comm_groups))]:
            send_recv_node = Node(
                "COMM",
                "SEND_RECV",
                f"mb{microbatch_id}.pipeline_stage{i-1}_to_{i}.fwd.send_recv",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["pipeline_transfer"],
                [fwd_stages[i-1][1].id]  # Depends on the post_pipeline_sync of the previous stage
            )
            fwd_send_recv_nodes.append(send_recv_node)
        fwd_stages[i][0].deps.extend([node.id for node in fwd_send_recv_nodes])  # The pre_pipeline_sync of the current stage depends on the SEND/RECV nodes

    bwd_stages:Dict[int,Tuple[Node, Node]] = dict()
    for i in range(num_pipeline_stages):
        layer_ids = list(reversed(range((num_pipeline_stages-i-1)*layers_per_stage, (num_pipeline_stages-i)*layers_per_stage)))
        # print(f"Layer_ids:{layer_ids}")
        bwd_stages[num_pipeline_stages-i-1] = backward_pipeline_stage(layer_ids,num_pipeline_stages-i-1,microbatch_id)

    #Wire them up
    for i in range(1,num_pipeline_stages):
        # Create SEND/RECV nodes. They will sit between the post_pipeline_sync of the previous stage and the pre_pipeline_sync of the current stage.
        pipeline_transfer_comm_groups = get_pp_transfer_comm_groups(i,i-1)
        bwd_send_recv_nodes = []
        for comm_group in pipeline_transfer_comm_groups[:min(MAX_COMM_GROUPS_PER_COMM, len(pipeline_transfer_comm_groups))]:
            send_recv_node = Node(
                "COMM",
                "SEND_RECV",
                f"mb{microbatch_id}.pipeline_stage{i}_to_{i-1}.bwd.send_recv",
                comm_group,
                RESOLVED_SHARDING_FORMULAS["pipeline_transfer"],
                [bwd_stages[i][1].id]  # Depends on the post_pipeline_sync of the current stage
            )
            bwd_send_recv_nodes.append(send_recv_node)
        bwd_stages[i-1][0].deps.extend([node.id for node in bwd_send_recv_nodes])

    # Connect forward and backward passes
    # This doesn't require a SEND_RECV because its the same ranks
    bwd_stages[num_pipeline_stages-1][0].deps.append(fwd_stages[num_pipeline_stages-1][1].id)

    return fwd_stages, bwd_stages

def get_pp_1f1b_schedule(num_pipeline_stages:int, num_microbatches:int):

    class Dir(enum.Enum):
        F = 1
        B = 2

    @dataclass
    class PPNode:
        dir:Dir
        microbatch:int

        def __str__(self):
            return f"{self.dir.name}{self.microbatch}"

    @dataclass
    class MBStatus:
        pp:int
        dir:Dir

        def __str__(self):
            return f"{self.pp},{self.dir.name}"

    @dataclass
    class PPRank:
        rank:int
        occupied:bool
        node:PPNode

        def __str__(self):
            if self.occupied:
                return str(self.node)
            else:
                return ""

    #Create hardware nodes for each PP rank
    ranks:Dict[int,PPRank] = {i:PPRank(rank=i, occupied=False, node=PPNode(dir=Dir.F, microbatch=-1)) for i in range(num_pipeline_stages)}

    # for i in range(num_pipeline_stages):
    #     print(f"Rank {i}: {ranks[i]}")

    #Maintain one list of to complete operation for each microbatch
    microbatch_ops:Dict[int,MBStatus] = {i:MBStatus(pp=0, dir=Dir.F) for i in range(num_microbatches)}

    # for i in range(num_microbatches):
    #     print(f"Microbatch {i}: {microbatch_ops[i]}")

    tick = 0

    steps:List[Dict[int,str]] = []

    #Number of forwards issued at stage i that haven't yet had their backward issued at
    #stage i. 1F1B's defining property is capping this at (num_pipeline_stages - i), so
    #a stage is only allowed to race ahead on new forwards up to that bound instead of
    #greedily issuing every forward that happens to be ready.
    in_flight:Dict[int,int] = {i:0 for i in range(num_pipeline_stages)}

    while True:

        if len(microbatch_ops) == 0:
            break

        #Reset ranks
        for i in range(num_pipeline_stages):
            ranks[i].occupied = False

        #Current step
        curr_step:Dict[int,str] = {pp_stage_id:"" for pp_stage_id,pp_stage in ranks.items()}

        def issue(mb_id:int, mb:MBStatus):
            ranks[mb.pp].occupied = True
            ranks[mb.pp].node = PPNode(dir=mb.dir, microbatch=mb_id)
            curr_step[mb.pp] = str(ranks[mb.pp].node)
            #Update the microbatch status to the next operation
            if mb.dir == Dir.F:
                if mb.pp == num_pipeline_stages - 1:
                    #Last stage, next op is backward
                    microbatch_ops[mb_id] = MBStatus(pp=mb.pp, dir=Dir.B)
                else:
                    #Next op is forward on next stage
                    microbatch_ops[mb_id] = MBStatus(pp=mb.pp + 1, dir=Dir.F)
            else:
                #Retiring this backward frees up this stage's in-flight slot.
                in_flight[mb.pp] -= 1
                if mb.pp == 0:
                    #Last stage, next op is done
                    del microbatch_ops[mb_id]
                else:
                    #Next op is backward on previous stage
                    microbatch_ops[mb_id] = MBStatus(pp=mb.pp - 1, dir=Dir.B)

        #Backward ops are issued first: they're never capped, and draining them before
        #considering any forward is what lets a capped-out stage make progress again in
        #the same tick a backward arrives, instead of losing a tick to ordering.
        for mb_id,mb in sorted(microbatch_ops.items()):
            if mb.dir != Dir.B or ranks[mb.pp].occupied:
                continue
            issue(mb_id, mb)

        #Forward ops only get issued up to the per-stage in-flight cap; beyond that the
        #rank is deliberately left idle (a bubble) even though the microbatch is ready,
        #which is exactly what bounds 1F1B's memory usage relative to GPipe.
        for mb_id,mb in sorted(microbatch_ops.items()):
            if mb.dir != Dir.F or ranks[mb.pp].occupied:
                continue
            if in_flight[mb.pp] >= num_pipeline_stages - mb.pp:
                continue
            in_flight[mb.pp] += 1
            issue(mb_id, mb)

        tick += 1

        # print(f"Tick {tick}")
        # for i in range(num_pipeline_stages):
        #         print(f"Rank {i}: {ranks[i]}")
        steps.append(curr_step)

    # print("Steps:")
    # for i, step in enumerate(steps):
    #     print(f"Tick {i}: {step}")

    display_steps:Dict[int,List[str]] = {}
    for step in steps:
        for pp_stage_id,op in step.items():
            if pp_stage_id not in display_steps:
                display_steps[pp_stage_id] = []
            display_steps[pp_stage_id].append(op)

    # for display_pp_stage_id,display_ops in display_steps.items():
    #     print(f"PP Stage {display_pp_stage_id}:",end='')
    #     op_list = [f"{op:^4}" for op in display_ops]
    #     print(" | ".join(op_list))

    dependency_chains:Dict[int,List[str]] = dict()
    for display_pp_stage_id,display_ops in display_steps.items():
        dependency_chains[display_pp_stage_id] = []
        for op in display_ops:
            if op != "":
                dependency_chains[display_pp_stage_id].append(op)

    return dependency_chains

def construct_1f1b_schedule(num_microbatches:int):
    #Get the dependency chains for each PP stage
    dependency_chains = get_pp_1f1b_schedule(PP, num_microbatches)

    #Generate the pipeline pass for each microbatch
    microbatch_passes:Dict[int,Tuple[Dict[int,Tuple[Node, Node]], Dict[int,Tuple[Node, Node]]]] = {}
    for microbatch_id in range(num_microbatches):
        microbatch_passes[microbatch_id] = pipeline_pass_for_single_microbatch(microbatch_id, NUM_LAYERS)

    #Wire up according to microbatch dependency chains
    for pp_stage_id,chain in dependency_chains.items():
        for i in range(1, len(chain)):
            prev_op = chain[i-1]
            curr_op = chain[i]
            prev_microbatch_id = int(prev_op[1:])
            curr_microbatch_id = int(curr_op[1:])
            prev_dir = prev_op[0]
            curr_dir = curr_op[0]

            if prev_microbatch_id == curr_microbatch_id:
                #This is a dependency within the same microbatch, which is already wired up in pipeline_pass_for_single_microbatch
                continue

            if prev_dir == "F" and curr_dir == "F":
                #Connect the post_pipeline_sync of the previous microbatch to the pre_pipeline_sync of the current microbatch
                microbatch_passes[curr_microbatch_id][0][pp_stage_id][0].deps.append(microbatch_passes[prev_microbatch_id][0][pp_stage_id][1].id)
            elif prev_dir == "B" and curr_dir == "B":
                #Connect the post_pipeline_sync of the previous microbatch to the pre_pipeline_sync of the current microbatch
                microbatch_passes[curr_microbatch_id][1][pp_stage_id][0].deps.append(microbatch_passes[prev_microbatch_id][1][pp_stage_id][1].id)
            elif prev_dir == "F" and curr_dir == "B":
                #Connect the post_pipeline_sync of the previous microbatch to the pre_pipeline_sync of the current microbatch
                microbatch_passes[curr_microbatch_id][1][pp_stage_id][0].deps.append(microbatch_passes[prev_microbatch_id][0][pp_stage_id][1].id)
            elif prev_dir == "B" and curr_dir == "F":
                #Connect the post_pipeline_sync of the previous microbatch to the pre_pipeline_sync of the current microbatch
                microbatch_passes[curr_microbatch_id][0][pp_stage_id][0].deps.append(microbatch_passes[prev_microbatch_id][1][pp_stage_id][1].id)
            else:
                raise ValueError(f"Invalid dependency chain: {prev_op} -> {curr_op}")

#Same reasoning as _MATMUL_EXPR_CACHE: individual dims (e.g. "S/cp") recur
#identically across thousands of matmul instances, so str() on each one is
#worth memoizing too rather than re-printing the same handful of dims over
#and over.
@functools.lru_cache(maxsize=None)
def _dim_str(dim:sympy.Expr) -> str:
    return str(dim)

def matmul_to_json(matmul:MatMul) -> Dict:
    return {
        "name": matmul.name,
        "inputA": [_dim_str(dim) for dim in matmul.inputA],
        "inputB": [_dim_str(dim) for dim in matmul.inputB],
        "contracting_dims": [_dim_str(dim) for dim in matmul.contracting_dims],
        "output": [_dim_str(dim) for dim in matmul.output],
        "FLOPs": matmul.FLOPs_str,
        "FLOPs_numeric": matmul.FLOPs_numeric,
        "tensor_size": matmul.tensor_size_str,
        "tensor_size_numeric": matmul.tensor_size_numeric,
    }

#Point-to-point subtypes, whose comm_group is [sender, receiver] -- collectives.py
#routes them from comm_group[0] to comm_group[1], so their order must survive
#into the trace.
POINT_TO_POINT_SUBTYPES = ("SEND", "RECV", "SEND_RECV")

def write_trace_to_json(nodes:List[Node], filepath:str, compressed:bool=True, axis_order:Tuple[str,...]=None) -> None:
    #comm_group is written as the literal list of involved NPU ids per node.
    #Collective comm_groups are written sorted (that sorted order is the ring
    #order collectives.py walks). Point-to-point ones keep their [sender,
    #receiver] order: sorting them used to turn every backward pipeline
    #transfer (stage i -> i-1, i.e. higher NPU id -> lower) into a forward one.
    trace = [
        {
            "id": node.id,
            "type": node.type,
            "subtype": node.subtype,
            "name": node.name,
            "comm_group": [int(npu_id) for npu_id in (node.comm_group if node.subtype in POINT_TO_POINT_SUBTYPES else sorted(node.comm_group))],
            "size": int(node.size),
            "deps": node.deps,
            "comps": [[matmul_to_json(matmul) for matmul in stage] for stage in node.comps],
        }
        for node in sorted(nodes, key=lambda n: n.id)
    ]
    #axis_order is provenance, not consumed by anything downstream of this
    #trace's own node ids (those already have it baked in) -- it's here so
    #analytical_model.py can cross-check it against the topology edgelist's
    #own Axis_order line and refuse to simulate a mismatched pair, instead of
    #silently producing a physically meaningless result.
    json_obj = {
        "nodes": trace,
        "axis_order": list(axis_order if axis_order is not None else AXIS_ORDER),
    }
    #Writes zstd-compressed directly by default -- the uncompressed form
    #(tens of GB for this project's larger configs) is never written to disk
    #at all. See compress.py's module docstring for the json.dumps()-vs-
    #json.dump() and compression-level reasoning; run compress.py directly
    #(`python src/tracegen/compress.py decompress ...`) to materialize a plain
    #.json for manual inspection, or pass compressed=False here to skip
    #compression entirely (e.g. for a small trace you want to read directly).
    if compressed:
        compress.write_compressed_trace(json_obj, filepath)
    else:
        with open(filepath, "w") as f:
            json.dump(json_obj, f)

def report_memory_footprint() -> None:
    """Computes and prints the peak per-rank memory footprint (worst-case
    pipeline stage -- stage 0, see mem_footprint.peak_rank_memory's
    docstring) using mem_footprint.py's standalone liveness model, plus which
    single step within a layer's forward/backward it's likely to occur in.

    reuse_fwd_weights=REUSE_FWD_FSDP mirrors --reuse-fwd-fsdp directly, and
    activation_recompute=RECOMPUTE_ACTIVATIONS mirrors --recompute-activations
    directly -- both this module's and mem_footprint.py's conventions now
    agree on what True means for each ("stays resident, no re-fetch/re-gather
    needed" and "dropped after forward, regenerated via a recompute segment"
    respectively), so both pass straight through with no inversion needed.
    """
    mem_footprint.SUBSTITUTE_VALUES.clear()
    mem_footprint.SUBSTITUTE_VALUES.update(SUBSTITUTE_VALUES)

    layer_repr = mem_footprint.LayerReprForFoorprint(activation_recompute=RECOMPUTE_ACTIVATIONS, reuse_fwd_weights=REUSE_FWD_FSDP)
    result = layer_repr.peak_rank_memory(
        pp_degree=PP,
        dp_degree=DP,
        layers_per_stage=NUM_LAYERS // PP,
        bytes_per_element=BYTES_PER_ELEMENT,
    )

    BYTES_TO_GB = 2**30

    working_set_bytes = result["total_peak"] * BYTES_PER_ELEMENT
    optimizer_bytes = result["optimizer_state_bytes_per_rank"]
    print()
    print("=== Peak memory footprint (worst-case rank, pipeline stage 0) ===")
    print(f"Assumptions: reuse_fwd_weights={REUSE_FWD_FSDP}, recompute_activations={RECOMPUTE_ACTIVATIONS}, {BYTES_PER_ELEMENT} bytes/element, dp={DP}")
    print(f"total_peak_bytes: {result['total_peak_bytes'] / BYTES_TO_GB:.2f} GB "
          f"(working set {result['total_peak']:,} elements = {working_set_bytes / BYTES_TO_GB:.2f} GB "
          f"+ optimizer state {optimizer_bytes / BYTES_TO_GB:.2f} GB)")
    print(f"likely step: '{result['peak_step_name']}' ({result['peak_step_phase']} pass)")
    print(f"breakdown:\npersistent_per_layer={result['persistent_per_layer']:,}\n"
          f"fwd_peak_per_layer={result['fwd_peak_per_layer']:,}\n"
          f"bwd_peak_per_layer={result['bwd_peak_per_layer']:,}")
    print(f"active_microbatch_peak={result['active_microbatch_peak']:,}\n"
          f"other_in_flight_contribution={result['other_in_flight_contribution']:,}")


#Divisibility checks for model and training config
def check_divisibility():
    DP=dp.subs(SUBSTITUTE_VALUES)
    CP=cp.subs(SUBSTITUTE_VALUES)
    PP=pp.subs(SUBSTITUTE_VALUES)
    TP=tp.subs(SUBSTITUTE_VALUES)
    microbatch_size=M.subs(SUBSTITUTE_VALUES)
    global_batch_size=B.subs(SUBSTITUTE_VALUES)
    num_layers=L.subs(SUBSTITUTE_VALUES)

    #Batch size should be divisible by DP
    assert global_batch_size % DP == 0, f"Batch size {global_batch_size} is not divisible by data parallelism {DP}"
    #Batch size // DP should be divisible by microbatches
    assert (global_batch_size // DP) % microbatch_size == 0, f"Batch size {global_batch_size} // data parallelism {DP} = {global_batch_size//DP} is not divisible by microbatches {microbatch_size}"
    #Number of layers should be divisible by PP
    assert num_layers % PP == 0, f"Number of layers {num_layers} is not divisible by pipeline parallelism {PP}"
    #H_k should be divisible by TP
    assert H_k.subs(SUBSTITUTE_VALUES) % TP == 0, f"Attention head size {H_k.subs(SUBSTITUTE_VALUES)} is not divisible by tensor parallelism {TP}"
    #D_ff should be divisible by TP
    assert D_ff.subs(SUBSTITUTE_VALUES) % TP == 0, f"Feedforward dimension {D_ff.subs(SUBSTITUTE_VALUES)} is not divisible by tensor parallelism {TP}"
    #S should be divisible by CP
    assert S.subs(SUBSTITUTE_VALUES) % CP == 0, f"Sequence length {S.subs(SUBSTITUTE_VALUES)} is not divisible by sequence parallelism {CP}"

def collectives_from_formulas() -> Counter:
    """Closed-form (collective_type, size, per_npu_bytes, num_nodes, axis) ->
    count. (collective_type, size, num_nodes, axis) matches the shape
    analyze_trace.count_collectives() returns from a real trace.json exactly
    -- size is the same total collective payload a trace node's "size" field
    holds -- so these symbolic counts can be diffed directly against what a
    generated trace actually contains, e.g.:

        formula_counts = collectives_from_formulas()
        real_counts = analyze_trace.count_collectives("trace.json")
        for (ctype, size, _, n, axis), count in formula_counts.items():
            real_count = real_counts[ctype, size, n, axis]
            if count != real_count:
                print(ctype, size, n, axis, count, "vs", real_count)

    per_npu_bytes is the extra column: how much data ONE NPU sends (== what
    it receives, by the ring's symmetry) for a single occurrence of that
    collective -- the quantity that actually represents per-link bandwidth
    demand, unlike "size" (the collective's total payload across every
    member). For an N-member ring running (N-1) steps of a size/N chunk, that
    is size*(N-1)/N (ALL_GATHER/REDUCE_SCATTER) or size*2*(N-1)/N
    (ALL_REDUCE, which is a reduce-scatter followed by an all-gather, so
    double the steps); SEND_RECV is already a single direct hop, so size
    passes through unchanged.
    """
    counts: Counter = Counter()

    def add(collective_type, size, direction_multiplier, num_nodes, axis, count):
        per_npu_bytes = int((direction_multiplier * size).subs(SUBSTITUTE_VALUES))
        counts[collective_type, size, per_npu_bytes, num_nodes, axis] += count

    #TP REDUCE SCATTER (sequence-parallel: replaces the plain all-reduce --
    #same combined bytes as 2*(tp-1)/tp split across this reduce-scatter and
    #the SP all-gather below, see sharding_formulas's own comment)
    tp_reduce_scatter_size = int(RESOLVED_SHARDING_FORMULAS["bwd_tp_reduce_scatter_attn"].subs(SUBSTITUTE_VALUES))
    #This (and the matching SP all-gather) happens twice per layer in forward
    #pass, twice per layer in backward pass -- once each for attn and ffn,
    #each direction -- for each microbatch for each layer for each DP and CP
    #group. Each NPU sends/receives 1/TP of data for (TP-1) steps.
    tp_reduce_scatter_count_fml = 4*L*(B/dp/M)*dp*cp
    tp_reduce_scatter_count = int(tp_reduce_scatter_count_fml.subs(SUBSTITUTE_VALUES))
    add("REDUCE_SCATTER", tp_reduce_scatter_size, (tp-1)/tp, TP, "TP", tp_reduce_scatter_count)

    #SP ALL GATHER (sequence-parallel: gathers X/RA/dA_o/dF_o across TP back
    #to the full [M,S/cp,D] wherever a TP-sharded matmul needs them). Two
    #groups of 4 per layer per microbatch: {fwd X-gather, fwd RA-gather,
    #bwd dA_o-gather, bwd dF_o-gather} are each the gather-in dual of one of
    #the 4 reduce-scatters above (same combined bytes as that single
    #collective's old 2*(tp-1)/tp all-reduce) -- but single_layer_backward_pass
    #also re-gathers X and RA a second time each, for comp_kvq_wgrad's and
    #comp_ffn_wgrad's matmuls, since the Node graph (like real
    #SP: see AsyncAllGatherLinear's own docstring on why forward doesn't keep
    #the gathered activation resident for wgrad) doesn't hold either gather's
    #result resident across that gap -- 6 total, not 4, genuinely more bytes
    #than the old all-reduces moved, not just a reshape of them. +2 more
    #(recomp.tp_all_gather.x/ra) when RECOMPUTE_ACTIVATIONS regenerates X's
    #and RA's gathers a third time inside single_layer_recompute.
    tp_all_gather_size = int(RESOLVED_SHARDING_FORMULAS["fwd_tp_all_gather_x"].subs(SUBSTITUTE_VALUES))
    tp_all_gather_count_fml = (8 if RECOMPUTE_ACTIVATIONS else 6)*L*(B/dp/M)*dp*cp
    tp_all_gather_count = int(tp_all_gather_count_fml.subs(SUBSTITUTE_VALUES))
    add("ALL_GATHER", tp_all_gather_size, (tp-1)/tp, TP, "TP", tp_all_gather_count)

    #CP ALL GATHER (We're considering gathering KV as 1 collective)
    cp_all_gather_size = int(RESOLVED_SHARDING_FORMULAS["fwd_cp_all_gather_kv"].subs(SUBSTITUTE_VALUES))
    #This all gather happens once per layer in forward pass
    #If we are recomputing activations, then we will need to do one in recompute segment
    #It happens for each microbatch for each layer for each DP group and TP group
    #Each NPU sends 1/CP of data, receives 1/CP of data per step for CP-1 steps
    cp_all_gather_count_fml = 2*L*(B/dp/M)*dp*tp if RECOMPUTE_ACTIVATIONS else 1*L*(B/dp/M)*dp*tp
    cp_all_gather_count = int(cp_all_gather_count_fml.subs(SUBSTITUTE_VALUES))
    add("ALL_GATHER", cp_all_gather_size, (cp-1)/cp, CP, "CP", cp_all_gather_count)

    #DP ALL GATHER
    dp_all_gather_size = int(RESOLVED_SHARDING_FORMULAS["fwd_fsdp_all_gather"].subs(SUBSTITUTE_VALUES))
    #If we are reusing weights then it happens once per layer in forward pass.
    #If we are not reusing weights then there will be an additional all gather in backward pass
    #It happens once per layer for only the first microbatch for each CP group and TP group
    #Each NPU sends 1/DP of data, receives 1/DP of data per step for DP-1 steps
    dp_all_gather_count_fml = 2*L*cp*tp if not REUSE_FWD_FSDP else L*cp*tp
    dp_all_gather_count = int(dp_all_gather_count_fml.subs(SUBSTITUTE_VALUES))
    add("ALL_GATHER", dp_all_gather_size, (dp-1)/dp, DP, "DP", dp_all_gather_count)

    #CP ALL REDUCE
    #This happens once per layer in backward pass for only last microbatch for each DP group and TP group
    #Each NPU sends 1/CP of data, receives 1/CP of data per step for 2*(CP-1) steps
    cp_all_reduce_size = int(RESOLVED_SHARDING_FORMULAS["bwd_cp_all_reduce"].subs(SUBSTITUTE_VALUES))
    cp_all_reduce_count_fml = L*dp*tp
    cp_all_reduce_count = int(cp_all_reduce_count_fml.subs(SUBSTITUTE_VALUES))
    add("ALL_REDUCE", cp_all_reduce_size, 2*(cp-1)/cp, CP, "CP", cp_all_reduce_count)

    #CP REDUCE SCATTER
    #This happens once per layer in backward pass for each microbatch for each DP group and TP group
    #Each NPU sends 1/CP of data, receives 1/CP of data per step for CP-1 steps
    cp_reduce_scatter_size = int(RESOLVED_SHARDING_FORMULAS["bwd_cp_reduce_scatter_kv"].subs(SUBSTITUTE_VALUES))
    cp_reduce_scatter_count_fml = L*(B/dp/M)*dp*tp
    cp_reduce_scatter_count = int(cp_reduce_scatter_count_fml.subs(SUBSTITUTE_VALUES))
    add("REDUCE_SCATTER", cp_reduce_scatter_size, (cp-1)/cp, CP, "CP", cp_reduce_scatter_count)

    #FSDP REDUCE SCATTER
    #This happens once per layer in backward pass for only the last microbatch for each CP group and TP group
    #(gradients accumulate across microbatches before being reduced, so it can't fire until the last one --
    #see single_layer_backward_pass's `if microbatch_id == num_microbatches - 1:` guard)
    #Each NPU sends 1/DP of data, receives 1/DP of data per step for DP-1 steps
    fsdp_reduce_scatter_size = int(RESOLVED_SHARDING_FORMULAS["bwd_fsdp_reduce_scatter"].subs(SUBSTITUTE_VALUES))
    fsdp_reduce_scatter_count_fml = L*cp*tp
    fsdp_reduce_scatter_count = int(fsdp_reduce_scatter_count_fml.subs(SUBSTITUTE_VALUES))
    add("REDUCE_SCATTER", fsdp_reduce_scatter_size, (dp-1)/dp, DP, "DP", fsdp_reduce_scatter_count)

    #Pipeline SEND/RECV
    #This happens once per microbatch for each pipeline stage transition
    #There are PP-1 transitions for each microbatch in forward direction and PP-1 transitions for each microbatch in backward direction
    #Each NPU sends its own data (its tp-shard, under SP) to next stage and receives the same from previous stage -- already a single direct hop, no ring division.
    pipeline_send_recv_size = int(RESOLVED_SHARDING_FORMULAS["pipeline_transfer"].subs(SUBSTITUTE_VALUES))
    pipeline_send_recv_count_fml = 2*(PP-1)*(B/dp/M)*cp*tp*dp
    pipeline_send_recv_count = int(pipeline_send_recv_count_fml.subs(SUBSTITUTE_VALUES))
    add("SEND_RECV", pipeline_send_recv_size, sympy.Integer(1), 2, "PP", pipeline_send_recv_count)

    return counts


def ring_bandwidth_ratios_from_formulas(
    *,
    num_layers: int,
    kv_heads: int,
    q_heads: int,
    head_dim: int,
    ffn_dim: int,
    vocab: int,
    seq_len: int,
    global_batch: int,
    microbatch_size: int,
    dp_degree: int,
    cp_degree: int,
    pp_degree: int,
    tp_degree: int,
    bytes_per_element: int = 2,
    recompute_activations: bool = False,
    reuse_fwd_fsdp: bool = False,
    split: str = "sqrt",
    inner_split: Dict[str, int] | None = None,
) -> Tuple[float, float, float]:
    """(dp_ratio, cp_ratio, pp_ratio) for gen_opt_topology.py's
    ring_bandwidth_ratios, derived from this exact config's own closed-form
    collective byte counts (collectives_from_formulas()) instead of a fixed
    static split -- the per-axis bandwidth each config actually needs varies
    with (dp, cp, pp, tp, microbatch_size, recompute, reuse), so one static
    ratio under- or over-provisions some rings depending on the config.

    split="sqrt" (default): ratio_a = sqrt(b_a) / sum_k sqrt(b_k), where b_a
    is the per-axis byte demand below. The rings mostly carry traffic at
    different times (CP/PP inside the layer's critical path, DP as FSDP
    prefetch), so their transfer times add up rather than overlap, and
    minimizing sum_a b_a / ratio_a subject to sum_a ratio_a = 1 gives
    ratio_a proportional to sqrt(b_a).

    split="bytes": ratio_a = b_a / sum_k b_k, the original byte-proportional
    split. It gives every ring the same busy time, which is only optimal if
    the rings all run concurrently and the step waits for the slowest. In
    practice it starves CP and PP, whose traffic is small but blocking. On
    dp256 cp8 pp1 tp8 mb4 (exp_ring_sweep_dp256_cp8_pp1_*) it gave CP
    3.9% (FP8) / 5.6% (BF16) and was 25% / 18% slower than the best grid
    point. The sqrt split gives CP 16.7% / 19.5%, within about 1% of the best
    point on both. Kept so older results can be reproduced.

    inner_split: {axis: ranks of that axis inside one interposer}, from
    coords.inner_split_for_domain_size (default: none of dp/cp/pp inside,
    i.e. the interposer is exactly one tp group). Only traffic that leaves
    the interposer needs ring bandwidth. For an axis with k ranks inside, a
    ring step crosses the interposer boundary on only 1 of every k hops, so
    its demand is divided by k; an axis that's entirely inside (outer size 1)
    has no ring and gets 0. PP counts the busiest interposer's boundary
    stages: min(2, outer_pp - 1) transfers per microbatch from 1/k of its
    NPUs.

    Per-axis demand is the bytes ONE NPU sends on that axis over the whole
    step (TP excluded -- TP never crosses the outer rings, it's
    interposer-local). That is what each interposer's port to that axis's
    ring has to carry (times tp, the same factor for every axis, so it
    cancels in the normalization). Sent only, not sent+received: links are
    directed, so the outgoing direction carries exactly what the NPU sends
    (and for the ring collectives, sent == received anyway).

    - DP/CP (ring collectives): collectives_from_formulas()'s count is a
      GLOBAL total across every independent ring on that axis, and every
      one of an occurrence's num_nodes members sends per_npu_bytes -- so
      the system-wide bytes are per_npu_bytes * count * num_nodes, spread
      evenly over all num_npus NPUs.
    - PP (SEND_RECV): that multiplier would be wrong here -- each counted
      transfer has ONE sender, not pp of them (multiplying by pp overstated
      PP by pp x its true average). Sends are also uneven across stages: a
      middle stage sends one fwd + one bwd transfer per microbatch, the
      first/last stage only one. Since the same ratio is applied to every
      interposer, PP is provisioned for its busiest NPU: min(2, pp-1)
      transfers per microbatch (pp=2 has no middle stage, so each stage
      sends once per microbatch; pp=1 has no PP traffic at all).

    Mutates this module's SUBSTITUTE_VALUES/RECOMPUTE_ACTIVATIONS/etc.
    globals via resolve_constants() -- safe to call repeatedly in the same
    process (unlike actual trace generation, nothing here touches Node's
    class-level id/registry state), but don't call it concurrently with an
    in-progress trace generation in the same process.
    """
    global SUBSTITUTE_VALUES, RECOMPUTE_ACTIVATIONS, REUSE_FWD_FSDP, BYTES_PER_ELEMENT
    SUBSTITUTE_VALUES = {
        L: num_layers, H_k: kv_heads, H_q: q_heads, D_h: head_dim, D_ff: ffn_dim, V: vocab,
        S: seq_len, B: global_batch, M: microbatch_size,
        dp: dp_degree, cp: cp_degree, pp: pp_degree, tp: tp_degree,
    }
    RECOMPUTE_ACTIVATIONS = recompute_activations
    REUSE_FWD_FSDP = reuse_fwd_fsdp
    BYTES_PER_ELEMENT = bytes_per_element
    resolve_constants()

    num_npus = dp_degree * cp_degree * pp_degree * tp_degree
    weights = {"DP": 0.0, "CP": 0.0, "PP": 0.0}
    for (_collective_type, _size, per_npu_bytes, num_nodes, axis), count in collectives_from_formulas().items():
        if axis in ("TP", "PP"):
            continue
        weights[axis] += per_npu_bytes * count * num_nodes / num_npus

    # PP: the busiest NPU's own sends (see docstring) -- min(2, pp-1)
    # transfers per microbatch, each of pipeline_transfer bytes.
    pp_sends_busiest_npu = int((sympy.Min(2, pp - 1) * B / dp / M).subs(SUBSTITUTE_VALUES))
    weights["PP"] = pp_sends_busiest_npu * int(RESOLVED_SHARDING_FORMULAS["pipeline_transfer"].subs(SUBSTITUTE_VALUES))

    # Only bytes that leave the interposer need ring bandwidth (see docstring).
    if inner_split:
        degrees = {"DP": dp_degree, "CP": cp_degree, "PP": pp_degree}
        for axis in ("DP", "CP", "PP"):
            k = inner_split.get(axis.lower(), 1)
            if k == 1:
                continue
            outer = degrees[axis] // k
            if outer == 1:
                weights[axis] = 0.0
            elif axis == "PP":
                weights[axis] = (min(2, outer - 1) * global_batch // dp_degree // microbatch_size
                                 * int(RESOLVED_SHARDING_FORMULAS["pipeline_transfer"].subs(SUBSTITUTE_VALUES)) / k)
            else:
                weights[axis] /= k

    if split == "sqrt":
        weights = {axis: math.sqrt(w) for axis, w in weights.items()}
    elif split != "bytes":
        raise ValueError(f"split must be 'sqrt' or 'bytes', got {split!r}")

    total_weight = sum(weights.values())
    if total_weight == 0:
        # No DP/CP/PP collectives at all (e.g. dp=cp=pp=1, pure TP) -- no
        # outer rings exist to provision either way, so the split is moot;
        # fall back to an even default rather than dividing by zero.
        return (1 / 3, 1 / 3, 1 / 3)
    return (weights["DP"] / total_weight, weights["CP"] / total_weight, weights["PP"] / total_weight)


def write_collectives_csv(counts: Counter, output) -> None:
    """Same row shape as analyze_trace.write_csv, plus the per_npu_bytes
    column collectives_from_formulas() adds (see its docstring)."""
    writer = csv.writer(output)
    writer.writerow(["collective_type", "size", "per_npu_bytes", "num_nodes", "axis", "number_of_times_encountered"])
    for (collective_type, size, per_npu_bytes, num_nodes, axis), count in sorted(counts.items()):
        writer.writerow([collective_type, size, per_npu_bytes, num_nodes, axis, count])


def report_collectives_from_formulas() -> None:
    """Prints collectives_from_formulas()'s closed-form counts as a CSV,
    in the same shape (plus the per_npu_bytes column) analyze_trace.py
    prints for a real trace.json, so the two can be diffed by eye (or piped
    to `diff`) against an analyze_trace run on the trace this same config
    would generate.
    """
    print()
    print("=== Collective counts (closed-form, from formulas) ===")
    write_collectives_csv(collectives_from_formulas(), sys.stdout)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate a analytical model compatible DAG from model and training config")
    parser.add_argument("--single-comm", "-s", action="store_true", help="Generate a single comm group for all communication operations")
    parser.add_argument("--layers", "-l", type=int, default=128, help="Number of layers in the model")
    parser.add_argument("--kv-heads",type=int,default=8,help="Number of key/value heads in the model")
    parser.add_argument("--q-heads",type=int,default=128,help="Number of query heads in the model")
    parser.add_argument("--head-dim",type=int,default=128,help="Dimension of each attention head")
    parser.add_argument("--ffn-dim",type=int,default=53248,help="Feedforward dimension in the model")
    parser.add_argument("--vocab",type=int,default=128000,help="Vocabulary size")
    parser.add_argument("--seq-len",type=int,default=8192,help="Sequence length")
    parser.add_argument("--batch-size",type=int,default=32*4,help="Global batch size")
    parser.add_argument("--microbatch-size",type=int,default=2,help="Microbatch size")
    parser.add_argument("--dp",type=int,default=4,help="Data parallelism degree")
    parser.add_argument("--cp",type=int,default=1,help="Sequence parallelism degree")
    parser.add_argument("--pp",type=int,default=4,help="Pipeline parallelism degree")
    parser.add_argument("--tp",type=int,default=8,help="Tensor parallelism degree")
    parser.add_argument(
        "--axis-order",
        type=coords.axis_order_arg,
        default=coords.DEFAULT_AXIS_ORDER,
        help="Outermost-to-innermost nesting of dp,cp,pp,tp into one global NPU rank, comma-separated "
             f"(default: {','.join(coords.DEFAULT_AXIS_ORDER)}). Must match whatever order the topology "
             "(gen_dgx_topology.py / gen_opt_topology.py) was generated with."
    )
    parser.add_argument("--output","-o",type=str,default="trace.json.zst",help="Output file path for the generated trace (written zstd-compressed; a .zst suffix is appended if missing)")
    parser.add_argument("--bytes-per-element",type=int,default=2,help="Bytes per element for MatMul tensor sizes (default: 2, bf16/fp16)")
    parser.add_argument(
        "--reuse-fwd-fsdp",
        action="store_true",
        help="Assume the FSDP-gathered weights from the forward pass are still resident when backward "
             "runs. Default: false -- backward's first microbatch on each stage re-fetches them via an "
             "extra fsdp_all_gather. Pass --reuse-fwd-fsdp to assume they're still resident instead "
             "(the original fsdp_all_gather-on-mb0-forward-only pattern, no extra backward gather)."
    )
    parser.add_argument(
        "--recompute-activations",
        action="store_true",
        help="Recompute activations in the backward pass instead of keeping them resident -- the standard "
             "'activation checkpointing' memory/compute tradeoff. Default: false -- activations stay "
             "resident from forward through backward, nothing dropped or regenerated. Pass "
             "--recompute-activations to instead drop F1/F2 and K/V/Q/K_hat/V_hat/S/A after forward and "
             "regenerate them via extra recompute nodes (single_layer_recompute) right before backward "
             "needs them."
    )
    parser.add_argument(
        "--fsdp-prefetch",
        choices=["stage", "layer"],
        default="stage",
        help="When each pipeline stage's first-microbatch forward FSDP all-gathers may start. 'stage' (default): "
             "at step start, independent of the stage's input -- with --reuse-fwd-fsdp the whole stage's gathers "
             "stream back-to-back from step start (weights stay resident anyway), without it only the first "
             "layer's gather moves to step start. 'layer': the original schedule, where a stage's first gather "
             "waits for microbatch 0 to arrive from the previous stage, so stages gather one after another "
             "during pipeline fill. Identical for pp=1 except for when the gathers are issued."
    )
    parser.add_argument("-m","--mem-only",action="store_true",help="Use this flag if you just want to know estimated memory footprint only and aren't interested in trace generation")
    parser.add_argument("-c","--coll-only",action="store_true",help="Use this flag if you just want to know the different collectives and their sizes and counts only and aren't interested in trace generation")
    parser.add_argument(
        "--lint-check",
        action="store_true",
        help="After writing the trace, load it back and run lint_trace.py's checks on it (valid DAG, single root, "
             "same-rank COMP ordering, using the fast ordering check); exit with status 1 if any fail. The trace file "
             "is kept either way, for inspection: run lint_trace.py --trace <file> --exhaustive on it to list every "
             "unordered pair. Ignored with --mem-only/--coll-only, which write no trace."
    )

    #I'm fixing the ordering for sharding axes based on how deep inside the model they are located
    #dp replicates entire model
    #cp is at sequence level
    #pp happens at multi layer level
    #tp and ep happen at sublayer level
    args = parser.parse_args()

    SUBSTITUTE_VALUES = {
        L: args.layers,
        H_k: args.kv_heads,
        H_q: args.q_heads,
        D_h: args.head_dim,
        D_ff: args.ffn_dim,
        V: args.vocab,
        S: args.seq_len,
        B: args.batch_size,
        M: args.microbatch_size,
        dp: args.dp,
        cp: args.cp,
        pp: args.pp,
        tp: args.tp
    }

    if args.single_comm:
        MAX_COMM_GROUPS_PER_COMM = 1
    else:
        MAX_COMM_GROUPS_PER_COMM = 1000000

    #Must be set before resolve_constants(), which bakes the current
    #BYTES_PER_ELEMENT into RESOLVED_SHARDING_FORMULAS (comm node sizes) and
    #the current AXIS_ORDER into AXIS_STRIDES -- resolving first and
    #overriding these after would silently keep using the stale module-level
    #defaults regardless of --bytes-per-element / --axis-order.
    BYTES_PER_ELEMENT = args.bytes_per_element
    REUSE_FWD_FSDP = args.reuse_fwd_fsdp
    RECOMPUTE_ACTIVATIONS = args.recompute_activations
    AXIS_ORDER = args.axis_order
    FSDP_PREFETCH = args.fsdp_prefetch

    resolve_constants()

    sharding_axes_symbols = [dp,cp,pp,tp]
    sharding_axes = [s.subs(SUBSTITUTE_VALUES) for s in sharding_axes_symbols]

    check_divisibility()

    print(f"NUM NPUS: {(tp*pp*cp*dp).subs(SUBSTITUTE_VALUES)}")

    # fwd_layers = forward_pipeline_stage([0,1,2,3],0,0)
    # bwd_layers = backward_pipeline_stage([3,2,1,0],0,0)

    # # print(bwd_layers[0][0].name)
    # # print(fwd_layers[1][1].name)
    # bwd_layers[0][0].deps.append(fwd_layers[-1][1].id)

    # pipeline_pass_for_single_microbatch(0,6)

    # all_nodes_single_layer_single_microbatch = Node._all_nodes

    # write_trace_to_json(list(all_nodes_single_layer_single_microbatch.values()), "trace_single_layer.json")

    #Wall time of each phase, for the summary printed at the very end.
    step_times = {}
    if not args.mem_only and not args.coll_only:
        gen_start_time = time.time()
        construct_1f1b_schedule(NUM_MICROBATCHES)
        assert not _STEP_START_GATHERS, f"{len(_STEP_START_GATHERS)} stage-start fsdp gathers were never attached to the step's root"
        gen_end_time = time.time()
        step_times["trace generation"] = gen_end_time - gen_start_time
        print(f"Generated trace in {gen_end_time - gen_start_time:.2f}s")

        output_path = args.output if compress.is_compressed(args.output) else args.output + compress.COMPRESSED_SUFFIX
        wr_start_time = time.time()
        write_trace_to_json(list(Node._all_nodes.values()), output_path)
        wr_end_time = time.time()
        step_times["trace writing"] = wr_end_time - wr_start_time
        print(f"Wrote trace to {output_path} in {wr_end_time - wr_start_time:.2f}s")

    report_memory_footprint()
    report_collectives_from_formulas()

    print((per_layer_weight_sizes()*tp*(L-2)+2*V*D).subs(SUBSTITUTE_VALUES))

    if args.lint_check:
        if args.mem_only or args.coll_only:
            print("\n--lint-check ignored: --mem-only/--coll-only write no trace to check.")
        else:
            #Imported here so plain trace generation doesn't depend on the
            #analytical package.
            from analytical.trace_io import load_trace
            from tracegen.lint_trace import run_checks
            print(f"\nLint-checking {output_path} ...")
            lint_start_time = time.time()
            lint_graph = load_trace(output_path)
            lint_loaded_time = time.time()
            lint_issues = run_checks(lint_graph)
            lint_end_time = time.time()
            step_times["lint check"] = lint_end_time - lint_start_time
            step_times["  loading the trace back"] = lint_loaded_time - lint_start_time
            step_times["  running the checks"] = lint_end_time - lint_loaded_time
            print(f"Lint check took {lint_end_time - lint_start_time:.2f}s")

    if step_times:
        print("\nTiming summary:")
        for step, seconds in step_times.items():
            print(f"  {step:<26s} {seconds:9.2f}s")
        if not args.lint_check:
            print(f"  {'lint check':<26s}   skipped (pass --lint-check to run it)")

    if args.lint_check and not (args.mem_only or args.coll_only):
        if lint_issues:
            print(f"LINT CHECK FAILED: {lint_issues} issue(s) in {output_path} (the trace was kept for inspection; "
                  f"lint_trace.py --trace {output_path} --exhaustive lists every unordered pair).", file=sys.stderr)
            sys.exit(1)
        print("Lint check passed.")
    # per_layer_hand_caclulated = 2*D*H_k*D_h+D*H_q*D_h+D*D+3*D*D_ff
    # print(per_layer_hand_caclulated.subs(SUBSTITUTE_VALUES))
    # print(per_layer_hand_caclulated)
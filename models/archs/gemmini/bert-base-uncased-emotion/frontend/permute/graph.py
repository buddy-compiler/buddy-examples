from buddy.compiler.graph.operation import MatmulOp, PermuteOp, AddMMOp
from buddy.compiler.graph.transform.fuse_ops import (
    decompose_addmm_to_mm_add,
    transpose_matmul_fusion,
)


def permute(graph):
    """x @ W.T of a Linear becomes one matmul with a transposed right operand,
    so every weight keeps the [out, in] layout of the checkpoint."""
    # The decomposition drops the trace of an addmm; its matmul keeps it.
    traces = {
        node.name: node.trace_meta for node in graph.body if isinstance(node, AddMMOp)
    }
    decompose_addmm_to_mm_add(graph)
    for name, trace in traces.items():
        graph.node_table[name + "_decomposed_mm"].trace_meta = trace
    for matmul in list(graph.body):
        if not isinstance(matmul, MatmulOp):
            continue
        weight = graph.node_table[matmul.args[1]]
        if not isinstance(weight, PermuteOp) or list(weight.args[1]) != [1, 0]:
            continue
        parents = [graph.node_table[name] for name in matmul.parents]
        transpose_matmul_fusion(
            graph, matmul, weight, parents, "transpose_matmul_fusion"
        )

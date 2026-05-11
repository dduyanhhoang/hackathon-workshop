"""Provide QCobalt helper functions for workshop notebooks using undirected graphs."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from networkx import Graph
    from numpy.typing import ArrayLike, NDArray


type Node = Hashable


def draw_graph(graph: Graph):
    """
    Visualise a weighted undirected graph.

    Args:
        graph: Undirected graph to visualise.
    """
    from matplotlib.pyplot import show, subplots
    from networkx import (
        draw_networkx,
        draw_networkx_edge_labels,
        get_edge_attributes,
        kamada_kawai_layout,
    )

    (figure, axes) = subplots()
    position_mapping = kamada_kawai_layout(graph)
    draw_networkx(graph, position_mapping, ax=axes, font_color="whitesmoke")
    edge_label_mapping = get_edge_attributes(graph, "weight")
    draw_networkx_edge_labels(
        graph, position_mapping, edge_labels=edge_label_mapping, ax=axes
    )
    axes.set_axis_off()
    figure.tight_layout()
    show()


def draw_cut(graph: Graph, cut: Mapping[Node, bool] | Collection[Node]):
    """
    Visualise a max-cut result on an undirected graph.

    Args:
        graph: Undirected problem graph.
        cut: Per-node binary set assignment, or one side of the cut.
    """
    from matplotlib.pyplot import show, subplots
    from networkx import (
        draw_networkx_edges,
        draw_networkx_labels,
        draw_networkx_nodes,
        kamada_kawai_layout,
    )

    if isinstance(cut, Mapping):
        for node in graph.nodes:
            if node not in cut:
                raise ValueError(f"Graph has node not in cut: {node!r}")

        for node in cut:
            if node not in graph.nodes:
                raise ValueError(f"Cut has node not in graph: {node!r}")

        selected_nodes = {node for node, value in cut.items() if value}
    else:
        selected_nodes = set(cut)
        for node in selected_nodes:
            if node not in graph.nodes:
                raise ValueError(f"Cut has node not in graph: {node!r}")

    (figure, axes) = subplots()

    set0 = [node for node in graph.nodes if node in selected_nodes]
    set1 = [node for node in graph.nodes if node not in selected_nodes]

    cut_edges = [
        (source, target)
        for source, target in graph.edges
        if (source in set0 and target not in set0)
        or (source in set1 and target not in set1)
    ]
    uncut_edges = [
        (source, target)
        for source, target in graph.edges
        if (source in set0 and target in set0)
        or (source in set1 and target in set1)
    ]

    position_mapping = kamada_kawai_layout(graph)
    draw_networkx_nodes(
        graph, position_mapping, nodelist=set0, node_color="tab:red", ax=axes
    )
    draw_networkx_nodes(
        graph, position_mapping, nodelist=set1, node_color="tab:green", ax=axes
    )
    draw_networkx_edges(
        graph, position_mapping, edgelist=cut_edges, style="dashed", ax=axes
    )
    draw_networkx_edges(graph, position_mapping, edgelist=uncut_edges, ax=axes)
    draw_networkx_labels(
        graph, position_mapping, font_color="whitesmoke", ax=axes
    )

    figure.tight_layout()
    axes.set_axis_off()
    show()


def draw_colouring(graph: Graph, colouring: Mapping[Node, int]):
    """
    Visualise a graph-colouring result on an undirected graph.

    Args:
        graph: Undirected problem graph.
        colouring: Per-node palette index assignment.
    """
    from matplotlib.colors import TABLEAU_COLORS
    from matplotlib.pyplot import show, subplots
    from networkx import (
        draw_networkx_edges,
        draw_networkx_labels,
        draw_networkx_nodes,
        kamada_kawai_layout,
    )

    (figure, axes) = subplots()
    colours = list(TABLEAU_COLORS)
    position_mapping = kamada_kawai_layout(graph)

    for node in graph.nodes:
        if node not in colouring:
            raise ValueError(f"Graph has node not in colouring: {node!r}")

    for node, colour in colouring.items():
        if node not in graph.nodes:
            raise ValueError(f"Colouring has node not in graph: {node!r}")
        if colour < 0 or colour >= len(colours):
            raise ValueError(f"Colour index out of range: {colour!r}")
        draw_networkx_nodes(
            graph,
            position_mapping,
            nodelist=[node],
            node_color=[colours[colour]],
            ax=axes,
        )

    draw_networkx_edges(graph, position_mapping, edgelist=graph.edges, ax=axes)
    draw_networkx_labels(
        graph, position_mapping, font_color="whitesmoke", ax=axes
    )
    figure.tight_layout()
    axes.set_axis_off()
    show()


def draw_cycle(graph: Graph, cycle: Sequence[Node]):
    """
    Visualise a cycle over a weighted undirected graph.

    Args:
        graph: Undirected graph to visualise.
        cycle: Cycle as an ordered sequence of nodes.
    """
    from matplotlib.pyplot import show, subplots
    from networkx import (
        draw_networkx_edge_labels,
        draw_networkx_edges,
        draw_networkx_labels,
        draw_networkx_nodes,
        get_edge_attributes,
        kamada_kawai_layout,
    )

    for node in cycle:
        if node not in graph.nodes:
            raise ValueError(f"Cycle has node not in graph: {node!r}")

    cycle_edges = [
        (cycle[index], cycle[(index + 1) % len(cycle)])
        for index in range(len(cycle))
    ]

    for edge in cycle_edges:
        if not graph.has_edge(*edge):
            raise ValueError(f"Cycle has edge not in graph: {edge!r}")

    undirected_cycle_edges = [frozenset(edge) for edge in cycle_edges]
    undirected_cycle_edge_set = set(undirected_cycle_edges)
    if len(undirected_cycle_edge_set) != len(undirected_cycle_edges):
        raise ValueError("Cycle contains repeated edges.")

    non_cycle_edges = [
        edge
        for edge in graph.edges
        if frozenset(edge) not in undirected_cycle_edge_set
    ]

    position_mapping = kamada_kawai_layout(graph)
    (figure, axes) = subplots()
    draw_networkx_edges(
        graph,
        position_mapping,
        edgelist=non_cycle_edges,
        edge_color="dimgray",
        style="dashed",
        ax=axes,
    )
    draw_networkx_nodes(graph, position_mapping, ax=axes)
    draw_networkx_edges(
        graph,
        position_mapping,
        edgelist=cycle_edges,
        arrows=True,
        arrowstyle="->",
        ax=axes,
    )
    draw_networkx_labels(
        graph, position_mapping, font_color="whitesmoke", ax=axes
    )
    draw_networkx_edge_labels(
        graph,
        position_mapping,
        edge_labels=get_edge_attributes(graph, "weight"),
        ax=axes,
    )
    figure.tight_layout()
    axes.set_axis_off()
    show()


def minimiser(Q: ArrayLike) -> NDArray:
    """
    Return the vector that minimises a QUBO matrix.

    Args:
        Q: QUBO coefficient matrix.

    Returns:
        Binary vector that minimises the objective function.
    """
    from numpy import arange, argmin, asarray

    try:
        Q = asarray(Q, dtype=float)
    except (ValueError, TypeError) as error:
        raise TypeError("Q must be a numeric matrix.") from error

    if Q.ndim != 2:
        raise ValueError(f"Q must be 2-dimensional, got {Q.ndim}.")

    if Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be square, got shape {Q.shape}.")

    n = Q.shape[0]

    # Every binary vector of length n, as rows of a (2^n × n) matrix.
    all_vectors = (arange(1 << n, dtype=int)[:, None] >> arange(n) & 1).astype(
        float
    )

    # Evaluate x^T Q x for each row x in a single vectorised pass.
    values = (all_vectors @ Q * all_vectors).sum(axis=1)

    return all_vectors[argmin(values)].astype(int)

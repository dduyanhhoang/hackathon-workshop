"""Tests for the QCobalt workshop helper library."""

from __future__ import annotations

import numpy as np
import pytest
from lib import draw_cut, minimiser
from matplotlib.pyplot import close
from networkx import Graph

# --- Validation ---


def test_reject_non_numeric_matrix():
    """Raise TypeError when Q contains non-numeric values."""
    with pytest.raises(TypeError, match="numeric matrix"):
        minimiser([["a", "b"], ["c", "d"]])


def test_reject_one_dimensional_input():
    """Raise ValueError when Q is a flat list instead of a matrix."""
    with pytest.raises(ValueError, match="2-dimensional"):
        minimiser([1, 2, 3])


def test_reject_non_square_matrix():
    """Raise ValueError when Q is rectangular."""
    with pytest.raises(ValueError, match="square"):
        minimiser([[1, 2, 3], [4, 5, 6]])


def test_reject_three_dimensional_input():
    """Raise ValueError when Q has too many dimensions."""
    with pytest.raises(ValueError, match="2-dimensional"):
        minimiser(np.zeros((2, 2, 2)))


def test_draw_cut_accepts_mapping(monkeypatch):
    """Accept a per-node mapping for max-cut visualisation."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    graph = Graph([("A", "B"), ("B", "C")])

    try:
        draw_cut(graph, {"A": True, "B": False, "C": True})
    finally:
        close("all")


def test_draw_cut_accepts_node_collection(monkeypatch):
    """Accept one side of the cut as a node collection."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    graph = Graph([("A", "B"), ("B", "C")])

    try:
        draw_cut(graph, {"A", "C"})
    finally:
        close("all")


# --- Correctness ---


def test_single_variable():
    """Minimise a 1×1 QUBO with a negative diagonal."""
    x = minimiser([[-3]])
    assert list(x) == [1]


def test_single_variable_positive():
    """Prefer x=0 when the diagonal entry is positive."""
    x = minimiser([[5]])
    assert list(x) == [0]


def test_identity_matrix():
    """Identity matrix: minimum is the zero vector."""
    x = minimiser(np.eye(3))
    assert list(x) == [0, 0, 0]


def test_negative_diagonal():
    """Negative diagonal with no off-diagonal terms: all ones."""
    Q = np.diag([-1, -2, -3])
    x = minimiser(Q)
    assert list(x) == [1, 1, 1]


def test_task_5_penalty_method():
    """Reproduce the QUBO from Task 5 of the Penalty Method notebook (P=4)."""
    P = 4
    Q = [
        [-5 - P, -2 + 2 * P, 2 * P],
        [0, -P, 2 * P],
        [0, 0, -3 - P],
    ]
    x = minimiser(Q)
    assert list(x) == [1, 0, 0]
    assert x.T @ np.asarray(Q, dtype=float) @ x == -9


def test_known_two_variable_qubo():
    """Off-diagonal coupling: x1=1, x2=0 minimises -5x1 + 3x1x2."""
    Q = [[-5, 3], [0, 0]]
    x = minimiser(Q)
    assert list(x) == [1, 0]


def test_return_type_is_ndarray():
    """Return value is a numpy array."""
    x = minimiser([[-1, 0], [0, -1]])
    assert isinstance(x, np.ndarray)


def test_return_values_are_binary():
    """Every element of the returned vector is 0 or 1."""
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((5, 5))
    x = minimiser(Q)
    assert set(x).issubset({0, 1})


def test_accepts_nested_lists():
    """Accept plain Python nested lists as input."""
    x = minimiser([[-1, 0], [0, -2]])
    assert list(x) == [1, 1]


def test_accepts_numpy_array():
    """Accept a numpy array as input."""
    Q = np.array([[-1, 0], [0, -2]], dtype=float)
    x = minimiser(Q)
    assert list(x) == [1, 1]


def test_result_is_global_minimum():
    """Verify the result has the smallest objective over all binary vectors."""
    rng = np.random.default_rng(99)
    Q = rng.standard_normal((6, 6))
    x = minimiser(Q)
    best_value = x.T @ Q @ x
    for bits in range(1 << 6):
        candidate = np.array([(bits >> j) & 1 for j in range(6)], dtype=float)
        assert candidate.T @ Q @ candidate >= best_value

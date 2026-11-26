"""Tests for the numpy warm-up (forestfire/grid_ops.py)."""

import numpy as np
import pytest

from forestfire.grid_ops import count_neighbors, neighbor_view

A = np.array([[1, 2, 3],
              [4, 5, 6]])


def test_east_neighbour():
    # out[r, c] = A[r, c + 1]; the last column has no east neighbour -> fill
    assert neighbor_view(A, 0, 1, 0).tolist() == [[2, 3, 0],
                                                  [5, 6, 0]]


def test_west_neighbour():
    assert neighbor_view(A, 0, -1, 0).tolist() == [[0, 1, 2],
                                                   [0, 4, 5]]


def test_south_neighbour():
    assert neighbor_view(A, 1, 0, -1).tolist() == [[4, 5, 6],
                                                   [-1, -1, -1]]


def test_north_neighbour():
    assert neighbor_view(A, -1, 0, -1).tolist() == [[-1, -1, -1],
                                                    [1, 2, 3]]


def test_zero_offset_is_a_copy_not_a_view():
    out = neighbor_view(A, 0, 0, 0)
    assert out.tolist() == A.tolist()
    out[0, 0] = 99
    assert A[0, 0] == 1  # input untouched


def test_keeps_dtype_and_shape():
    b = np.zeros((4, 7), dtype=np.uint8)
    out = neighbor_view(b, 1, 0, 3)
    assert out.dtype == np.uint8 and out.shape == (4, 7)


@pytest.mark.parametrize("dy,dx", [(-1, 0), (1, 0), (0, -1), (0, 1)])
def test_does_not_wrap_around(dy, dx):
    # np.roll would wrap; walls must not. Only fill or original values may appear.
    b = np.arange(16).reshape(4, 4)
    out = neighbor_view(b, dy, dx, -1)
    assert (out == -1).sum() == 4


def test_count_neighbors_plus_shape():
    m = np.zeros((3, 3), dtype=bool)
    m[1, 1] = True
    assert count_neighbors(m).tolist() == [[0, 1, 0],
                                           [1, 0, 1],
                                           [0, 1, 0]]


def test_count_neighbors_all_true_shows_walls():
    m = np.ones((3, 4), dtype=bool)
    assert count_neighbors(m).tolist() == [[2, 3, 3, 2],
                                           [3, 4, 4, 3],
                                           [2, 3, 3, 2]]

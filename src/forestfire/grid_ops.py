"""numpy warm-up. YOU WRITE both functions. Read docs/01_numpy_warmup.md first.

These are the two tools step() needs: "what is my neighbour at offset (dy, dx)?"
for every cell at once, and "how many of my 4 neighbours satisfy X?".

Tests: tests/test_grid_ops.py   Run: uv run pytest tests/test_grid_ops.py -v
"""

from __future__ import annotations

import numpy as np

# The 4-neighbourhood as (dy, dx) offsets FROM a cell TO its neighbour.
# Order matters wherever you pick "the first" neighbour, so keep it fixed.
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),  # north (row above)
    (1, 0),   # south (row below)
    (0, -1),  # west  (column to the left)
    (0, 1),   # east  (column to the right)
)


def neighbor_view(arr: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    """YOU WRITE. Return an array `out`, same shape and dtype as `arr`, where

        out[r, c] == arr[r + dy, c + dx]   if (r + dy, c + dx) is inside the grid
        out[r, c] == fill                  otherwise (the grid has walls, no wrap-around)

    dy and dx are each in {-1, 0, 1}.

    In words: "for every cell, the value of its neighbour in direction (dy, dx)".
    Example: neighbor_view(grid, 0, 1, EMPTY) == BURNING is a mask of cells whose
    EAST neighbour is on fire.

    Hint: make an array full of `fill`, then copy one slice of `arr` into one slice
    of it. No Python loops over cells. Do NOT use np.roll: it wraps around the edges.
    """
    raise NotImplementedError


def count_neighbors(mask: np.ndarray) -> np.ndarray:
    """YOU WRITE. `mask` is a bool array. Return an int array, same shape, where each
    cell holds how many of its 4 neighbours are True. Cells beyond the wall count as False.

    Hint: use neighbor_view once per offset in NEIGHBOR_OFFSETS and add the results.
    """
    raise NotImplementedError

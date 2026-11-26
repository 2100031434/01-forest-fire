# 01 · numpy warm-up

You'll write `neighbor_view` and `count_neighbors` in `src/forestfire/grid_ops.py`.
Try each snippet below in `uv run python` before you start.

## 1. An array is a typed block of numbers, not a list of lists

```python
import numpy as np
g = np.array([[0, 1, 1],
              [2, 1, 0]], dtype=np.uint8)
g.shape    # (2, 3) -> (rows, cols) = (height, width)
g.dtype    # uint8: every element is the same type
g[1, 0]    # 2: row 1, column 0. Think g[y, x]; row 0 is the TOP.
```

## 2. Operations apply to every element at once

```python
g == 1          # array of bools, same shape: a "mask"
(g == 1).sum()  # 3: True counts as 1
(g == 1).mean() # 0.5: fraction of cells that are trees
```

This replaces the loop `for r ...: for c ...: if g[r][c] == 1: count += 1`, and runs
around 100x faster because the loop happens inside numpy's C code.

## 3. Masks select and assign

```python
g[g == 2] = 3                 # every burning cell becomes ash, one line
burning = g == 2
trees = g == 1
trees & ~burning              # & (and), | (or), ~ (not). NOT `and`/`or`/`not`.
np.where(trees, 10, 0)        # pick per cell: 10 where trees, else 0
```

Gotcha: `&` binds tighter than `==`, so `g == 1 & m > 0.5` does not mean what it looks
like. Always bracket comparisons: `(g == 1) & (m > 0.5)`.

## 4. Slices, and views vs copies

```python
a = np.arange(12).reshape(3, 4)
a[1:, :]     # rows 1..end, all columns
a[:, :-1]    # all rows, every column except the last
v = a[0:2, 0:2]
v[0, 0] = 99 # this CHANGES a too: a slice is a view of the same memory
c = a.copy() # an independent copy
```

The view-vs-copy rule causes most "why did my old state change?!" bugs. `step()` must
return a new state and leave the old one alone, which is why `ForestState.copy()` exists.

## 5. Shifting a grid to see neighbours

Here's the idea behind `neighbor_view(arr, dy=0, dx=1, fill)`: "for each cell, the value
to its east". The cell at column c needs `arr[:, c+1]`. So:

```text
arr:      out (east neighbour, fill = 0):
1 2 3     2 3 0
4 5 6     5 6 0
```

The result's columns `0..w-2` come from the input's columns `1..w-1`, and the last
column gets `fill`. Work out the general slice for any dy, dx in {-1, 0, 1}. Draw it on
paper for (0, -1) and (1, 0) first.

Why not `np.roll`? It wraps around: the east neighbour of the last column would be the
first column. That gives a torus world, and you chose walls.

## Your turn

```bash
uv run pytest tests/test_grid_ops.py -v
```

Get all of those green, then paste me your code for review before moving on.

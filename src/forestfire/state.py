"""The world's data: what each cell is, plus per-cell moisture and fire bookkeeping.

Everything here is plain numpy arrays of shape (height, width). Index a cell as
arr[row, col], i.e. arr[y, x]. Row 0 is the TOP of the screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from forestfire.config import SimConfig

# Cell states. uint8 keeps a 150x150 grid at 22 KB and makes comparisons fast.
EMPTY: np.uint8 = np.uint8(0)
TREE: np.uint8 = np.uint8(1)
BURNING: np.uint8 = np.uint8(2)
ASH: np.uint8 = np.uint8(3)

NO_FIRE = 0  # fire_id value for cells that are not burning


@dataclass
class ForestState:
    grid: np.ndarray            # uint8, one of EMPTY/TREE/BURNING/ASH
    moisture: np.ndarray        # float64 in [0, 1], fixed for the whole run
    ash_timer: np.ndarray       # int16, ticks left before an ASH cell turns EMPTY
    fire_id: np.ndarray         # int32, which fire a BURNING cell belongs to (NO_FIRE elsewhere)
    tick: int = 0
    next_fire_id: int = 1       # id given to the next lightning strike
    fire_sizes: dict[int, int] = field(default_factory=dict)  # fire id -> cells it has ignited

    def copy(self) -> ForestState:
        return ForestState(
            grid=self.grid.copy(),
            moisture=self.moisture,  # never changes, safe to share
            ash_timer=self.ash_timer.copy(),
            fire_id=self.fire_id.copy(),
            tick=self.tick,
            next_fire_id=self.next_fire_id,
            fire_sizes=dict(self.fire_sizes),
        )

    @property
    def tree_density(self) -> float:
        return float(np.mean(self.grid == TREE))


def make_moisture(height: int, width: int, mean: float, variation: float,
                  smoothing: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth random moisture field: white noise, blurred into patches, rescaled.

    Blurring makes neighbouring cells similar, so you get wet valleys and dry ridges
    instead of salt-and-pepper noise. Uses `rng`, so it is part of the seeded run.
    """
    noise = rng.random((height, width))
    if smoothing > 0:
        noise = _box_blur(_box_blur(noise, smoothing), smoothing)
    std = noise.std()
    z = (noise - noise.mean()) / std if std > 0 else np.zeros_like(noise)
    return np.clip(mean + variation * z, 0.0, 1.0)


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Average each cell with its neighbours within radius r (edges repeat outward).

    Trick: with a running sum c, the sum of a[i-r .. i+r] is c[i+r+1] - c[i-r].
    That makes the blur O(n) no matter how large r is.
    """
    k = 2 * r + 1
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        padded = np.pad(a, ((r, r), (0, 0)), mode="edge")
        c = np.cumsum(padded, axis=0)
        c = np.concatenate([np.zeros((1, c.shape[1])), c], axis=0)
        a = (c[k:] - c[:-k]) / k
        a = np.moveaxis(a, 0, axis)
    return a


def init_state(cfg: SimConfig, rng: np.random.Generator) -> ForestState:
    """Build tick-0 state. The ORDER of rng calls here is part of the reproducibility contract."""
    h, w = cfg.grid.height, cfg.grid.width
    m = cfg.moisture
    moisture = make_moisture(h, w, m.mean, m.variation, m.smoothing, rng)
    trees = rng.random((h, w)) < cfg.grid.initial_tree_density
    grid = np.where(trees, TREE, EMPTY).astype(np.uint8)
    return ForestState(
        grid=grid,
        moisture=moisture,
        ash_timer=np.zeros((h, w), dtype=np.int16),
        fire_id=np.zeros((h, w), dtype=np.int32),
    )


def active_fire_ids(state: ForestState) -> set[int]:
    return set(np.unique(state.fire_id[state.grid == BURNING]).tolist())


def completed_fire_sizes(state: ForestState, min_fire_id: int = 1) -> list[int]:
    """Sizes of fires that have fully burned out, optionally only those with id >= min_fire_id."""
    active = active_fire_ids(state)
    return [size for fid, size in sorted(state.fire_sizes.items())
            if fid >= min_fire_id and fid not in active]

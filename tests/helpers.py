"""Build tiny hand-made worlds from strings so tests are readable.

    '.' empty   'T' tree   'B' burning   'A' ash
"""

import numpy as np

from forestfire.config import config_from_dict
from forestfire.state import ASH, BURNING, EMPTY, TREE, ForestState

CHARS = {".": EMPTY, "T": TREE, "B": BURNING, "A": ASH}
SYMBOLS = {int(v): k for k, v in CHARS.items()}


def make_grid(rows: list[str]) -> np.ndarray:
    return np.array([[CHARS[ch] for ch in row] for row in rows], dtype=np.uint8)


def show(grid: np.ndarray) -> list[str]:
    """Inverse of make_grid, so assertion failures print a readable picture."""
    return ["".join(SYMBOLS[int(v)] for v in row) for row in grid]


def make_state(rows: list[str], fire: int = 1, ash_timer: int = 0, moisture: float = 0.0) -> ForestState:
    """Every B cell gets fire id `fire`; every A cell gets `ash_timer`."""
    grid = make_grid(rows)
    fire_id = np.where(grid == BURNING, fire, 0).astype(np.int32)
    timers = np.where(grid == ASH, ash_timer, 0).astype(np.int16)
    n_burning = int((grid == BURNING).sum())
    return ForestState(
        grid=grid,
        moisture=np.full(grid.shape, moisture),
        ash_timer=timers,
        fire_id=fire_id,
        next_fire_id=fire + 1 if n_burning else 1,
        fire_sizes={fire: n_burning} if n_burning else {},
    )


def make_cfg(p_grow=0.0, p_lightning=0.0, p_spread=1.0, ash_duration=3,
             wind="E", wind_strength=0.0, **extra):
    data = {
        "rates": {"p_grow": p_grow, "p_lightning": p_lightning, "p_spread": p_spread},
        "ash_duration": ash_duration,
        "wind": {"blows_toward": wind, "strength": wind_strength},
    }
    data.update(extra)
    return config_from_dict(data)

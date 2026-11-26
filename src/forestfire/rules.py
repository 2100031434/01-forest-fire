"""The rules of the world. YOU WRITE every function in this file.
Read docs/02_rules_and_step.md first.

Tests: tests/test_rules.py and tests/test_determinism.py
Run:   uv run pytest tests/test_rules.py -v

Write them in this order: ignition_probability -> spread -> lightning -> step.
"""

from __future__ import annotations

import numpy as np

from forestfire.config import SimConfig
from forestfire.grid_ops import NEIGHBOR_OFFSETS, neighbor_view  # noqa: F401  (you'll use these)
from forestfire.state import ASH, BURNING, EMPTY, NO_FIRE, TREE, ForestState  # noqa: F401


def wind_alignment(offset: tuple[int, int], wind_vector: tuple[int, int]) -> int:
    """Given: how well fire travelling from a neighbour into a cell lines up with the wind.

    `offset` points from the TARGET tree to its BURNING neighbour, so the fire travels
    the opposite way: -offset. The dot product with the wind vector gives
        +1 the fire is moving downwind (easier), -1 upwind (harder), 0 crosswind.
    Example: wind blows E (0, 1); the burning neighbour is to the WEST, offset (0, -1);
    fire moves (0, 1), i.e. east, with the wind: alignment +1.
    """
    fire_dy, fire_dx = -offset[0], -offset[1]
    return fire_dy * wind_vector[0] + fire_dx * wind_vector[1]


def ignition_probability(p_spread: float, moisture: np.ndarray, alignment: int,
                         wind_strength: float) -> np.ndarray:
    """YOU WRITE. Chance a tree catches fire from ONE burning neighbour.

        p = p_spread * (1 - moisture) * (1 + wind_strength * alignment)

    then clipped into [0, 1]. Returns an array shaped like `moisture`.
    Why the clip? With alignment +1 and strength 0.5, p_spread 0.9 gives 1.35.
    """
    raise NotImplementedError


def spread(grid: np.ndarray, fire_id: np.ndarray, moisture: np.ndarray,
           p_spread: float, wind_vector: tuple[int, int], wind_strength: float,
           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """YOU WRITE. Decide which TREES catch fire this tick from their burning neighbours.

    Returns (catches, inherited_id):
      catches       bool array, True where a TREE ignites this tick.
                    Only TREE cells may be True.
      inherited_id  int32 array, the fire id each newly caught cell joins: the id of one
                    of its burning neighbours. Value doesn't matter where catches is False.

    Rules:
    - Each burning neighbour is an independent chance. With per-neighbour chances
      p1..pk, P(catch) = 1 - (1 - p1)(1 - p2)...(1 - pk).
      (Non-burning neighbours contribute p = 0, i.e. a factor of 1.)
    - Draw EXACTLY ONE rng.random(grid.shape) per call, ALWAYS, even if nothing is
      burning. A fixed number of draws keeps the random stream aligned: see the docs.
    - For inherited_id, use the first burning neighbour in NEIGHBOR_OFFSETS order.
    - Use only `grid` as given (this tick's state). Never look at cells you've just ignited.
    """
    raise NotImplementedError


def lightning(candidates: np.ndarray, p_lightning: float,
              rng: np.random.Generator) -> tuple[int, int] | None:
    """YOU WRITE. Maybe strike one random candidate tree.

    candidates  bool array, True for trees that lightning may hit.
    Returns the (row, col) struck, or None.

    Draw order (keep it exact, the determinism test depends on it being consistent):
      1. Always draw one rng.random(). If it is >= p_lightning: return None.
      2. If there are no candidates: return None.
      3. Otherwise pick uniformly among candidates with one rng.integers(...) call.
    Hint: np.flatnonzero(candidates) gives flat indices; np.unravel_index turns one back
    into (row, col). Convert to plain ints before returning.
    """
    raise NotImplementedError


def step(state: ForestState, cfg: SimConfig, rng: np.random.Generator) -> ForestState:
    """YOU WRITE. Advance the world by one tick and return a NEW ForestState.
    Do not modify `state` (call state.copy() to start the new one).

    Every decision reads the OLD grid (synchronous update). In this order:

      1. BURNING -> ASH, with ash_timer = cfg.ash_duration and fire_id = NO_FIRE.
      2. Existing ASH: ash_timer -= 1; when it reaches 0 the cell becomes EMPTY.
         (A cell that just became ash this tick is NOT decremented.)
      3. spread(...): trees that catch become BURNING with their inherited fire id.
      4. lightning(...): candidates are old TREE cells that did not catch in step 3.
         A strike makes that cell BURNING with id = next_fire_id, then increment it.
      5. Growth: old EMPTY cells become TREE with probability cfg.rates.p_grow.
         Draw exactly one rng.random(grid.shape), always.
      6. Update fire_sizes: each newly burning cell adds 1 to its fire's count
         (the lightning-struck cell counts too, so a fire that never spreads has size 1).
      7. tick += 1.

    The rng calls happen in the order spread -> lightning -> growth. Keep it that way.
    """
    raise NotImplementedError

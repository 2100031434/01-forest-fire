"""Run a whole simulation headless (no window). Used by tests and the experiment script."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forestfire.config import SimConfig
from forestfire.rules import step
from forestfire.state import ForestState, completed_fire_sizes, init_state


@dataclass
class RunResult:
    seed: int
    densities: np.ndarray   # tree density at every tick, shape (ticks + 1,)
    fire_sizes: list[int]   # sizes of completed fires that started after burn_in
    final_state: ForestState


def make_rng(seed: int) -> np.random.Generator:
    """The ONLY place a random generator is created. One seed -> one stream of numbers."""
    return np.random.default_rng(seed)


def simulate(cfg: SimConfig, ticks: int, seed: int | None = None, burn_in: int = 0) -> RunResult:
    seed = cfg.seed if seed is None else seed
    rng = make_rng(seed)
    state = init_state(cfg, rng)

    densities = np.empty(ticks + 1)
    densities[0] = state.tree_density
    first_counted_fire = 1
    for t in range(1, ticks + 1):
        if t == burn_in:
            # Fires numbered from here on started after the burn-in period.
            first_counted_fire = state.next_fire_id
        state = step(state, cfg, rng)
        densities[t] = state.tree_density

    return RunResult(
        seed=seed,
        densities=densities,
        fire_sizes=completed_fire_sizes(state, min_fire_id=first_counted_fire),
        final_state=state,
    )

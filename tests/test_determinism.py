"""Same seed + same config = identical run. This is the reproducibility contract."""

import numpy as np

from forestfire.config import config_from_dict
from forestfire.sim import simulate

CFG = config_from_dict({
    "grid": {"width": 40, "height": 40, "initial_tree_density": 0.6},
    "rates": {"p_grow": 0.02, "p_lightning": 0.2, "p_spread": 0.8},
    "wind": {"blows_toward": "N", "strength": 0.4},
})


def run(seed):
    return simulate(CFG, ticks=300, seed=seed)


def test_same_seed_identical_run():
    a, b = run(7), run(7)
    assert np.array_equal(a.densities, b.densities)
    assert np.array_equal(a.final_state.grid, b.final_state.grid)
    assert np.array_equal(a.final_state.fire_id, b.final_state.fire_id)
    assert np.array_equal(a.final_state.ash_timer, b.final_state.ash_timer)
    assert a.final_state.fire_sizes == b.final_state.fire_sizes
    assert a.fire_sizes == b.fire_sizes


def test_different_seed_different_run():
    assert not np.array_equal(run(7).densities, run(8).densities)


def test_global_numpy_random_has_no_effect():
    # If anything secretly used np.random.* (the global generator), this would fail.
    np.random.seed(1)
    a = run(7)
    np.random.seed(999)
    b = run(7)
    assert np.array_equal(a.densities, b.densities)


def test_fires_actually_happen():
    # Guards against a "reproducible" sim that is reproducibly doing nothing.
    r = run(7)
    assert len(r.final_state.fire_sizes) > 5
    assert max(r.final_state.fire_sizes.values()) > 1

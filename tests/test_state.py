import numpy as np

from forestfire.config import config_from_dict
from forestfire.state import EMPTY, TREE, completed_fire_sizes, init_state, make_moisture
from helpers import make_state


def test_init_state_shapes_and_values():
    cfg = config_from_dict({"grid": {"width": 30, "height": 20, "initial_tree_density": 0.5}})
    s = init_state(cfg, np.random.default_rng(0))
    assert s.grid.shape == (20, 30)
    assert set(np.unique(s.grid)) <= {EMPTY, TREE}
    assert 0.35 < s.tree_density < 0.65
    assert s.moisture.min() >= 0 and s.moisture.max() <= 1


def test_moisture_is_seeded():
    a = make_moisture(40, 40, 0.3, 0.3, 5, np.random.default_rng(1))
    b = make_moisture(40, 40, 0.3, 0.3, 5, np.random.default_rng(1))
    c = make_moisture(40, 40, 0.3, 0.3, 5, np.random.default_rng(2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_smoothing_makes_neighbours_similar():
    rough = make_moisture(60, 60, 0.5, 0.2, 0, np.random.default_rng(0))
    smooth = make_moisture(60, 60, 0.5, 0.2, 6, np.random.default_rng(0))
    def neighbour_diff(m):
        return np.abs(np.diff(m, axis=1)).mean()
    assert neighbour_diff(smooth) < neighbour_diff(rough) / 3


def test_completed_fire_sizes_skips_active_fires():
    s = make_state(["B.."], fire=2)
    s.fire_sizes = {1: 10, 2: 3}
    assert completed_fire_sizes(s) == [10]

"""Tests for the rules you write (forestfire/rules.py).

Probabilities of exactly 0 or 1 give deterministic answers, so most tests use those.
The few statistical tests run many trials and allow generous tolerance.
"""

import numpy as np


from forestfire.rules import ignition_probability, lightning, spread, step, wind_alignment
from forestfire.state import BURNING, NO_FIRE, TREE
from helpers import make_cfg, make_grid, make_state, show

EAST = (0, 1)
NORTH = (-1, 0)


def rng(seed=0):
    return np.random.default_rng(seed)


def draws_match(rng_used, rng_fresh, n_fresh_shape):
    """True if rng_used consumed exactly what rng_fresh.random(n_fresh_shape) consumes."""
    rng_fresh.random(n_fresh_shape)
    return rng_used.random() == rng_fresh.random()


# ---------------------------------------------------------------- wind_alignment (given)

def test_wind_alignment_given_helper():
    assert wind_alignment((0, -1), EAST) == 1    # burning neighbour to the west, fire moves east
    assert wind_alignment((0, 1), EAST) == -1    # neighbour to the east, fire moves west (upwind)
    assert wind_alignment((-1, 0), EAST) == 0    # crosswind


# ---------------------------------------------------------------- ignition_probability

class TestIgnitionProbability:
    def test_dry_calm(self):
        p = ignition_probability(0.6, np.zeros((2, 2)), alignment=0, wind_strength=0.5)
        assert np.allclose(p, 0.6)

    def test_soaked_never_ignites(self):
        p = ignition_probability(1.0, np.ones((2, 2)), alignment=1, wind_strength=1.0)
        assert np.allclose(p, 0.0)

    def test_moisture_scales_linearly(self):
        p = ignition_probability(0.8, np.array([[0.0, 0.25, 0.5]]), 0, 0.0)
        assert np.allclose(p, [[0.8, 0.6, 0.4]])

    def test_downwind_boost_is_clipped_to_one(self):
        p = ignition_probability(0.9, np.zeros((1, 1)), alignment=1, wind_strength=0.5)
        assert np.allclose(p, 1.0)

    def test_full_upwind_is_zero(self):
        p = ignition_probability(0.9, np.zeros((1, 1)), alignment=-1, wind_strength=1.0)
        assert np.allclose(p, 0.0)

    def test_returns_array_shaped_like_moisture(self):
        assert ignition_probability(0.5, np.zeros((3, 5)), 0, 0.0).shape == (3, 5)


# ---------------------------------------------------------------- spread

def do_spread(rows, fire=1, moisture=0.0, p=1.0, wind=EAST, strength=0.0, seed=0):
    s = make_state(rows, fire=fire, moisture=moisture)
    return spread(s.grid, s.fire_id, s.moisture, p, wind, strength, rng(seed))


class TestSpread:
    def test_certain_spread_reaches_all_four_neighbours(self):
        catches, _ = do_spread(["TTT",
                                "TBT",
                                "TTT"])
        assert catches.tolist() == [[False, True, False],
                                    [True, False, True],
                                    [False, True, False]]  # no diagonals

    def test_only_trees_catch(self):
        catches, _ = do_spread([".A.",
                                "TBB",
                                ".T."])
        assert catches.tolist() == [[False, False, False],
                                    [True, False, False],   # burning cells don't "catch" again
                                    [False, True, False]]

    def test_inherits_fire_id(self):
        catches, ids = do_spread(["TBT"], fire=7)
        assert catches.tolist() == [[True, False, True]]
        assert ids[0, 0] == 7 and ids[0, 2] == 7

    def test_inherits_first_neighbour_in_offset_order(self):
        # Centre tree has burning N (id 1) and burning E (id 2). N comes first.
        s = make_state([".B.",
                        ".TB",
                        "..."])
        s.fire_id[1, 2] = 2
        catches, ids = spread(s.grid, s.fire_id, s.moisture, 1.0, EAST, 0.0, rng())
        assert catches[1, 1] and ids[1, 1] == 1

    def test_soaked_trees_never_catch(self):
        catches, _ = do_spread(["TTT", "TBT", "TTT"], moisture=1.0)
        assert not catches.any()

    def test_does_not_chain_within_one_tick(self):
        catches, _ = do_spread(["BTTTT"])
        assert catches.tolist() == [[False, True, False, False, False]]

    def test_works_at_walls(self):
        catches, _ = do_spread(["BT", "TT"])
        assert catches.tolist() == [[False, True], [True, False]]

    def test_strong_wind_blocks_upwind_and_forces_downwind(self):
        # Wind blows E with strength 1, p_spread 0.5:
        #   east tree (downwind)  p = 0.5 * 2 = 1  -> always
        #   west tree (upwind)    p = 0.5 * 0 = 0  -> never
        rows = [".T.",
                "TBT",
                ".T."]
        east = west = 0
        for seed in range(200):
            catches, _ = do_spread(rows, p=0.5, strength=1.0, seed=seed)
            east += catches[1, 2]
            west += catches[1, 0]
        assert east == 200
        assert west == 0

    def test_crosswind_is_unaffected(self):
        rows = [".T.", ".B.", "..."]
        hits = sum(do_spread(rows, p=0.5, strength=1.0, seed=s)[0][0, 1] for s in range(2000))
        assert 0.45 < hits / 2000 < 0.55

    def test_two_burning_neighbours_combine(self):
        # P = 1 - (1 - 0.5)(1 - 0.5) = 0.75
        rows = ["BTB"]
        hits = sum(do_spread(rows, p=0.5, seed=s)[0][0, 1] for s in range(2000))
        assert 0.71 < hits / 2000 < 0.79

    def test_draws_exactly_one_grid_of_randoms(self):
        for rows in (["TTT", "TBT", "TTT"], ["TTT", "TTT", "TTT"]):  # with and without fire
            s = make_state(rows)
            used = rng(5)
            spread(s.grid, s.fire_id, s.moisture, 0.5, EAST, 0.3, used)
            assert draws_match(used, rng(5), s.grid.shape)

    def test_does_not_modify_inputs(self):
        s = make_state(["TBT"])
        before = s.grid.copy(), s.fire_id.copy()
        spread(s.grid, s.fire_id, s.moisture, 1.0, EAST, 0.0, rng())
        assert np.array_equal(s.grid, before[0]) and np.array_equal(s.fire_id, before[1])


# ---------------------------------------------------------------- lightning

class TestLightning:
    def test_never_strikes_with_p_zero(self):
        assert lightning(np.ones((3, 3), bool), 0.0, rng()) is None

    def test_no_candidates_no_strike(self):
        assert lightning(np.zeros((3, 3), bool), 1.0, rng()) is None

    def test_hits_the_only_candidate(self):
        c = np.zeros((4, 5), bool)
        c[2, 3] = True
        hit = lightning(c, 1.0, rng())
        assert hit == (2, 3)
        assert all(type(v) is int for v in hit)

    def test_only_hits_candidates_and_covers_them_all(self):
        c = make_grid(["T.T", "...", "T.T"]) == TREE
        hits = {lightning(c, 1.0, rng(s)) for s in range(200)}
        assert hits == {(0, 0), (0, 2), (2, 0), (2, 2)}

    def test_miss_consumes_exactly_one_random(self):
        used = rng(3)
        lightning(np.ones((3, 3), bool), 0.0, used)
        assert draws_match(used, rng(3), None)


# ---------------------------------------------------------------- step

class TestStep:
    def test_returns_new_state_and_leaves_old_alone(self):
        s = make_state(["TBT"])
        grid_before = s.grid.copy()
        new = step(s, make_cfg(), rng())
        assert new is not s
        assert np.array_equal(s.grid, grid_before)
        assert s.tick == 0 and new.tick == 1

    def test_burning_becomes_ash_with_timer(self):
        new = step(make_state(["B"]), make_cfg(ash_duration=3), rng())
        assert show(new.grid) == ["A"]
        assert new.ash_timer[0, 0] == 3
        assert new.fire_id[0, 0] == NO_FIRE

    def test_ash_counts_down_then_empties(self):
        s = make_state(["B"])
        cfg = make_cfg(ash_duration=2)
        seen = []
        for _ in range(4):
            s = step(s, cfg, rng())
            seen.append(show(s.grid)[0])
        # tick1: just became ash (timer 2), tick2: timer 1, tick3: timer 0 -> empty
        assert seen == ["A", "A", ".", "."]

    def test_fire_front_moves_one_cell_per_tick(self):
        s = make_state(["BTTT"])
        cfg = make_cfg(ash_duration=5)
        frames = []
        for _ in range(3):
            s = step(s, cfg, rng())
            frames.append(show(s.grid)[0])
        assert frames == ["ABTT", "AABT", "AAAB"]

    def test_fire_size_accumulates(self):
        s = make_state(["BTTTT"], fire=1)
        for _ in range(6):
            s = step(s, make_cfg(), rng())
        assert s.fire_sizes == {1: 5}

    def test_lightning_starts_a_new_fire(self):
        s = make_state(["...", ".T.", "..."])
        new = step(s, make_cfg(p_lightning=1.0), rng())
        assert new.grid[1, 1] == BURNING
        assert new.fire_id[1, 1] == 1
        assert new.next_fire_id == 2
        assert new.fire_sizes == {1: 1}

    def test_lightning_does_not_hit_a_tree_that_just_caught(self):
        # The only tree catches by spread, so lightning has no candidate.
        s = make_state(["BT"], fire=1)
        new = step(s, make_cfg(p_lightning=1.0), rng())
        assert new.next_fire_id == 2  # unchanged: no new fire started
        assert new.fire_sizes == {1: 2}

    def test_growth_only_on_old_empty_cells(self):
        # Ash about to expire becomes EMPTY this tick, but doesn't regrow until next tick.
        s = make_state([".A", ".T"], ash_timer=1)
        new = step(s, make_cfg(p_grow=1.0), rng())
        assert show(new.grid) == ["T.", "TT"]

    def test_no_growth_when_p_grow_zero(self):
        new = step(make_state(["...", "..."]), make_cfg(p_grow=0.0), rng())
        assert not (new.grid == TREE).any()

    def test_growth_rate_is_about_p_grow(self):
        s = make_state(["." * 100] * 100)
        new = step(s, make_cfg(p_grow=0.3), rng())
        assert 0.27 < (new.grid == TREE).mean() < 0.33

    def test_full_run_without_fire_fills_forest(self):
        s = make_state(["." * 10] * 10)
        r = rng()
        for _ in range(200):
            s = step(s, make_cfg(p_grow=0.1), r)
        assert (s.grid == TREE).all()
        assert s.tick == 200

    def test_no_spontaneous_fire_without_lightning(self):
        s = make_state(["T.A"])
        for _ in range(20):
            s = step(s, make_cfg(p_grow=0.5), rng())
        assert not (s.grid == BURNING).any()

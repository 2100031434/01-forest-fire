# 02 · The rules and `step()`

Write these in `src/forestfire/rules.py`, in this order. After each one, run its tests
and send me the code for review.

```bash
uv run pytest tests/test_rules.py -v -k IgnitionProbability
uv run pytest tests/test_rules.py -v -k Spread
uv run pytest tests/test_rules.py -v -k Lightning
uv run pytest tests/test_rules.py -v -k Step
uv run pytest tests/test_determinism.py -v
```

## Idea 1: synchronous update

All cells update "at the same instant". Every decision in a tick reads the **old** grid
and writes into a **new** one. If you updated cells in place, fire would race across a
whole row in one tick when scanning left-to-right, and only one cell per tick when
scanning right-to-left. The physics would then depend on your loop order.
`test_fire_front_moves_one_cell_per_tick` checks this.

## Idea 2: per-neighbour probability

`ignition_probability` is the chance that **one** burning neighbour lights a tree:

```text
p = p_spread × (1 − moisture) × (1 + wind_strength × alignment),  clipped to [0, 1]
```

- `(1 − moisture)`: a soaked tree (1.0) can never catch, a dry one (0.0) gets the full chance.
- `alignment` is +1 downwind, −1 upwind, 0 crosswind (`wind_alignment` is given; read it).
  With strength 1, upwind spread is impossible and downwind spread doubles.

## Idea 3: combining several burning neighbours

Neighbours are independent chances. It's easier to compute the chance of **escaping**
all of them:

```text
P(escape) = (1 − p_N)(1 − p_S)(1 − p_W)(1 − p_E)      # non-burning neighbour: p = 0
P(catch)  = 1 − P(escape)
```

Then a single uniform random draw `u` per cell decides: the tree catches if `u < P(catch)`.
Draw the whole grid at once with `rng.random(grid.shape)`.

## Idea 4: keep the random stream aligned (why the docstrings are strict about draws)

A seeded `Generator` is a long, fixed sequence of numbers. Each call takes the next ones.
Reproducibility means the same calls in the same order get the same numbers. If `spread`
skipped its draw on ticks with no fire, every later draw would shift. Runs would still be
reproducible, but a harmless refactor (say, adding an early `return`) would quietly change
every result after it. Fixed draw counts make the stream predictable:

```text
tick:  spread  ->  lightning  ->  growth
       H×W         1 (+1 if hit)   H×W
```

Rules that protect this: one `Generator`, created in `sim.make_rng`, passed down
explicitly. Never `np.random.random()`, never `import random`.
`test_global_numpy_random_has_no_effect` catches the first mistake.

## Idea 5: fire identity

Lightning starts fire number `next_fire_id`. A tree that catches inherits the id of a
burning neighbour, so every cell knows which strike it came from, and
`fire_sizes[id] += 1` counts each fire. When no burning cell carries an id, that fire is
over and its size is final (`state.completed_fire_sizes`). Fires that merge keep separate
ids; the first neighbour in `NEIGHBOR_OFFSETS` order wins, which is arbitrary but
deterministic.

## `step()` checklist

Read the docstring in `rules.py`. Questions to answer before you code:

1. Which cells does each rule look at: old grid or new grid?
2. A cell is ash with `ash_timer == 1`. What is it after this tick? Can it grow a tree this tick?
3. Why must lightning exclude trees that just caught from spread?
4. What does `state.copy()` copy, and what does it share? Why is sharing `moisture` safe?

When `test_determinism.py` passes, run `uv run forestfire-view` and watch.

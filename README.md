# Forest fire — learning project 1

A 2D forest-fire cellular automaton: trees grow, lightning strikes, fire spreads
(biased by moisture and wind), burning turns to ash, ash clears.

## Setup

```bash
uv sync                 # creates .venv with numpy, pygame-ce, matplotlib, pyyaml, pytest
uv run pytest           # run all tests
```

`requirements.txt` is exported from `uv.lock` (`uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`)
for anyone using plain pip.

## Your path

| Step | You write | Read | Tests |
| --- | --- | --- | --- |
| 1 | `grid_ops.neighbor_view`, `count_neighbors` | `docs/01_numpy_warmup.md` | `tests/test_grid_ops.py` |
| 2 | `rules.ignition_probability` | `docs/02_rules_and_step.md` | `-k IgnitionProbability` |
| 3 | `rules.spread` | same | `-k Spread` |
| 4 | `rules.lightning` | same | `-k Lightning` |
| 5 | `rules.step` | same | `-k Step`, `tests/test_determinism.py` |
| 6 | Predict, run experiments, explain | — | — |

After each step, ask for a code review before moving on.

## Run it

```bash
uv run forestfire-view                     # live window (starts paused: press space)
uv run forestfire-view --seed 7
uv run forestfire-experiments              # 50 seeds -> results/*.png + summary.json
uv run forestfire-experiments --set rates.p_grow=0.03 --tag fastgrow
```

## Layout

```text
config.yaml              all knobs; same seed + config = identical run
src/forestfire/
  config.py              YAML -> frozen dataclasses (rejects typos)
  state.py               cell states, ForestState, moisture field, initial world
  grid_ops.py            YOU WRITE: neighbour helpers (numpy warm-up)
  rules.py               YOU WRITE: ignition, spread, lightning, step()
  sim.py                 headless run loop (owns the single RNG)
  viewer.py              pygame window
  experiments.py         many seeds -> plots
tests/                   pytest; helpers.py builds tiny worlds from strings
```

"""Load config.yaml into typed, immutable dataclasses.

Why dataclasses instead of passing the raw dict around?
- A typo like `p_grwo` raises an error at load time instead of silently using a default.
- `frozen=True` means nothing can change the config mid-run, which matters for reproducibility.
- Your editor can autocomplete `cfg.rates.p_grow`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# (dy, dx) in grid coordinates: rows grow downward, so "north" is dy = -1.
WIND_VECTORS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "S": (1, 0),
    "E": (0, 1),
    "W": (0, -1),
}


@dataclass(frozen=True)
class GridConfig:
    width: int = 150
    height: int = 150
    initial_tree_density: float = 0.5


@dataclass(frozen=True)
class RatesConfig:
    p_grow: float = 0.01
    p_lightning: float = 0.1
    p_spread: float = 0.9


@dataclass(frozen=True)
class MoistureConfig:
    mean: float = 0.3
    variation: float = 0.3
    smoothing: int = 6


@dataclass(frozen=True)
class WindConfig:
    blows_toward: str = "E"
    strength: float = 0.5

    @property
    def vector(self) -> tuple[int, int]:
        return WIND_VECTORS[self.blows_toward]


@dataclass(frozen=True)
class ViewerConfig:
    cell_size: int = 5
    fps: int = 30


@dataclass(frozen=True)
class ExperimentConfig:
    n_seeds: int = 50
    ticks: int = 2000
    burn_in: int = 200
    output_dir: str = "results"


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    grid: GridConfig = field(default_factory=GridConfig)
    rates: RatesConfig = field(default_factory=RatesConfig)
    ash_duration: int = 3
    moisture: MoistureConfig = field(default_factory=MoistureConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def __post_init__(self) -> None:
        _check_prob("rates.p_grow", self.rates.p_grow)
        _check_prob("rates.p_lightning", self.rates.p_lightning)
        _check_prob("rates.p_spread", self.rates.p_spread)
        _check_prob("grid.initial_tree_density", self.grid.initial_tree_density)
        _check_prob("moisture.mean", self.moisture.mean)
        _check_prob("wind.strength", self.wind.strength)
        if self.wind.blows_toward not in WIND_VECTORS:
            raise ValueError(f"wind.blows_toward must be one of {list(WIND_VECTORS)}")
        if self.ash_duration < 1:
            raise ValueError("ash_duration must be >= 1")

    def replace(self, **changes: Any) -> SimConfig:
        """Return a copy with some fields changed, e.g. cfg.replace(seed=7)."""
        return dataclasses.replace(self, **changes)


def _check_prob(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _build(cls: type, data: dict[str, Any], path: str = "") -> Any:
    """Recursively turn a dict into dataclass `cls`, rejecting unknown keys."""
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown config key(s) at '{path or 'root'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        default = known[name].default_factory if known[name].default_factory is not dataclasses.MISSING else None
        sub_cls = type(default()) if default is not None else None
        if sub_cls is not None and dataclasses.is_dataclass(sub_cls) and isinstance(value, dict):
            kwargs[name] = _build(sub_cls, value, f"{path}.{name}".lstrip("."))
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> SimConfig:
    return _build(SimConfig, data)


def load_config(path: str | Path = "config.yaml") -> SimConfig:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data)

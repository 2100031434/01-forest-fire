from pathlib import Path

import pytest

from forestfire.config import config_from_dict, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_project_config_loads():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.seed == 42
    assert cfg.experiment.n_seeds == 50
    assert cfg.wind.vector == (0, 1)  # E


def test_missing_keys_use_defaults():
    cfg = config_from_dict({"rates": {"p_grow": 0.05}})
    assert cfg.rates.p_grow == 0.05
    assert cfg.rates.p_spread == 0.9  # default kept


def test_typo_in_key_is_an_error():
    with pytest.raises(ValueError, match="p_grwo"):
        config_from_dict({"rates": {"p_grwo": 0.05}})


def test_probability_out_of_range_is_an_error():
    with pytest.raises(ValueError, match="p_lightning"):
        config_from_dict({"rates": {"p_lightning": 1.5}})


def test_bad_wind_direction_is_an_error():
    with pytest.raises(ValueError, match="blows_toward"):
        config_from_dict({"wind": {"blows_toward": "NE"}})


def test_config_is_immutable():
    cfg = config_from_dict({})
    with pytest.raises(AttributeError):
        cfg.seed = 1  # type: ignore[misc]

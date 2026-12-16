from __future__ import annotations

from pathlib import Path

import pytest

from icecream import config


def test_default_config_loads() -> None:
    cfg = config.load()
    assert cfg.analysis.folds >= 2
    assert cfg.data.url.startswith("https://")
    assert isinstance(cfg.targeting.lift_at, tuple)


def test_overrides_replace_only_named_values() -> None:
    cfg = config.load()
    small = cfg.with_overrides(repeats=2)
    assert small.analysis.repeats == 2
    assert small.analysis.folds == cfg.analysis.folds
    assert cfg.analysis.repeats == config.load().analysis.repeats  # original untouched


def test_unknown_override_fails() -> None:
    with pytest.raises(config.ConfigError, match="unknown"):
        config.load().with_overrides(repeat=2)


@pytest.mark.parametrize(("key", "value"), [("folds", 1), ("fdr_q", 1.5), ("folds", "5")])
def test_overrides_are_checked(key: str, value: object) -> None:
    with pytest.raises(config.ConfigError):
        config.load().with_overrides(**{key: value})


def test_as_dict_round_trips_to_plain_types() -> None:
    d = config.load().as_dict()
    assert set(d) == {"data", "analysis", "targeting", "experiment"}
    assert isinstance(d["targeting"]["lift_at"], list)


def test_missing_key_fails(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("fdr_q = 0.05\n", "")
    path = tmp_path / "c.toml"
    path.write_text(text)
    with pytest.raises(config.ConfigError, match="fdr_q"):
        config.load(path)


def test_implausible_value_fails(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text().replace("folds = 5", "folds = 1")
    path = tmp_path / "c.toml"
    path.write_text(text)
    with pytest.raises(config.ConfigError, match="folds must be at least 2"):
        config.load(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("folds = 5", 'folds = "5"'),
        ("power = 0.8\n", "power = true\n"),
        ("effects = [0.25, 0.50, 1.00]", 'effects = ["a"]'),
    ],
)
def test_wrong_types_fail(tmp_path: Path, old: str, new: str) -> None:
    text = config.CONFIG_FILE.read_text()
    assert old in text
    path = tmp_path / "c.toml"
    path.write_text(text.replace(old, new))
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load(path)


def test_integers_are_accepted_for_floats(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(config.CONFIG_FILE.read_text().replace("logistic_c = 1.0", "logistic_c = 1"))
    assert config.load(path).targeting.logistic_c == 1.0


def test_repeats_stay_clear_of_the_experiment_seed_stream() -> None:
    with pytest.raises(config.ConfigError, match="below 900"):
        config.load().with_overrides(repeats=900)

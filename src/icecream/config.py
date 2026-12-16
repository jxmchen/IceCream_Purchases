"""Settings: read from configs/default.toml into typed, frozen objects.

The TOML file is the single source of truth. Loading checks every key, its
type and its range, so a typo or an impossible value fails at start-up
instead of halfway through a run. Overrides go through the same checks.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "configs" / "default.toml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RUNS_DIR = DATA_DIR / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"

USER_AGENT = "icecream-coupons-analysis/0.1 (reproducible research)"


class ConfigError(ValueError):
    """The settings file is missing a key, has a wrong type, or an impossible value."""


@dataclass(frozen=True)
class DataConfig:
    url: str
    file: str
    sha256: str


@dataclass(frozen=True)
class AnalysisConfig:
    seed: int
    folds: int
    repeats: int
    fdr_q: float
    bootstrap: int
    near_free_share: float
    mechanical_sims: int
    small_effect_cents: float


@dataclass(frozen=True)
class TargetingConfig:
    lift_at: tuple[float, ...]
    history_prior: float
    logistic_c: float
    boosting_learning_rate: float
    boosting_iterations: int
    same_model_margin: float
    ship_auc_floor: float


@dataclass(frozen=True)
class ExperimentConfig:
    effects: tuple[float, ...]
    alpha: float
    power: float
    power_sims: int
    power_tolerance: float


@dataclass(frozen=True)
class Config:
    data: DataConfig
    analysis: AnalysisConfig
    targeting: TargetingConfig
    experiment: ExperimentConfig

    def with_overrides(self, **analysis: Any) -> Config:
        """A checked copy with some [analysis] values replaced (e.g. repeats=2)."""
        unknown = set(analysis) - {f.name for f in fields(AnalysisConfig)}
        if unknown:
            raise ConfigError(f"unknown analysis settings: {sorted(unknown)}")
        for name, value in analysis.items():
            _check_type(AnalysisConfig, "analysis", name, value)
        cfg = replace(self, analysis=replace(self.analysis, **analysis))
        _check_ranges(cfg)
        return cfg

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            section.name: {
                f.name: _plain(getattr(getattr(self, section.name), f.name))
                for f in fields(getattr(self, section.name))
            }
            for section in fields(self)
        }


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _check_type(cls: type, section: str, name: str, value: Any) -> None:
    hint = get_type_hints(cls)[name]
    ok: bool
    if hint is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif hint is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
    elif hint is str:
        ok = isinstance(value, str)
    else:  # tuple[float, ...]
        ok = isinstance(value, list | tuple) and all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in value
        )
    if not ok:
        raise ConfigError(f"[{section}] {name} = {value!r} has the wrong type ({hint})")


def _section(cls: type, raw: dict[str, Any], name: str) -> Any:
    if name not in raw:
        raise ConfigError(f"config is missing the [{name}] section")
    values = raw[name]
    expected = {f.name for f in fields(cls)}
    missing, extra = expected - set(values), set(values) - expected
    if missing or extra:
        raise ConfigError(f"[{name}]: missing {sorted(missing)}, unknown {sorted(extra)}")
    for key, value in values.items():
        _check_type(cls, name, key, value)
    return cls(
        **{
            k: tuple(float(x) for x in v)
            if isinstance(v, list)
            else float(v)
            if get_type_hints(cls)[k] is float
            else v
            for k, v in values.items()
        }
    )


def _check_ranges(cfg: Config) -> None:
    a, t, e = cfg.analysis, cfg.targeting, cfg.experiment
    problems = [
        msg
        for bad, msg in [
            (a.folds < 2, "folds must be at least 2"),
            (a.repeats < 1, "repeats must be at least 1"),
            # seed streams 900+ belong to the experiment design (experiment.py)
            (a.repeats >= 900, "repeats must be below 900"),
            (not 0 < a.fdr_q < 1, "fdr_q must be between 0 and 1"),
            (a.bootstrap < 100, "bootstrap must be at least 100"),
            (not 0 < a.near_free_share <= 1, "near_free_share must be in (0, 1]"),
            (a.mechanical_sims < 100, "mechanical_sims must be at least 100"),
            (a.small_effect_cents < 0, "small_effect_cents can't be negative"),
            (not t.lift_at or not all(0 < x < 1 for x in t.lift_at), "lift_at must be in (0, 1)"),
            (t.history_prior < 0, "history_prior can't be negative"),
            (t.logistic_c <= 0, "logistic_c must be positive"),
            (not 0 < t.boosting_learning_rate <= 1, "boosting_learning_rate must be in (0, 1]"),
            (t.boosting_iterations < 1, "boosting_iterations must be at least 1"),
            (not 0 <= t.same_model_margin < 0.1, "same_model_margin must be in [0, 0.1)"),
            (not 0 <= t.ship_auc_floor < 1, "ship_auc_floor must be in [0, 1)"),
            (not e.effects or not all(x > 0 for x in e.effects), "effects must be positive"),
            (not 0 < e.alpha < 0.5, "alpha must be in (0, 0.5)"),
            (not 0.5 < e.power < 1, "power must be in (0.5, 1)"),
            (e.power_sims < 100, "power_sims must be at least 100"),
            (not 0 < e.power_tolerance < 0.2, "power_tolerance must be in (0, 0.2)"),
            (not cfg.data.url.startswith("https://"), "[data] url must be https"),
            (len(cfg.data.sha256) != 64, "[data] sha256 must be 64 hex characters"),
        ]
        if bad
    ]
    if problems:
        raise ConfigError("implausible settings: " + "; ".join(problems))


def load(path: Path = CONFIG_FILE) -> Config:
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} isn't valid TOML: {e}") from e
    cfg = Config(
        data=_section(DataConfig, raw, "data"),
        analysis=_section(AnalysisConfig, raw, "analysis"),
        targeting=_section(TargetingConfig, raw, "targeting"),
        experiment=_section(ExperimentConfig, raw, "experiment"),
    )
    _check_ranges(cfg)
    return cfg

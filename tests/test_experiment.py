from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from icecream import config, data, experiment
from icecream import features as feat

from .conftest import synthetic_csv


@pytest.fixture
def df() -> pd.DataFrame:
    return feat.prepare(data.parse(synthetic_csv(n_households=400, seed=7)))


@pytest.fixture
def cfg() -> config.Config:
    c = config.load()
    return replace(c, experiment=replace(c.experiment, power_sims=400, effects=(2.0,)))


def test_sample_size_formula() -> None:
    # z = 1.959964 + 0.841621 = 2.801585; 2 z^2 * 9 / 1 = 141.28 -> 142
    assert experiment.sample_size(9.0, 1.0, 0.05, 0.8) == 142
    n = experiment.sample_size(9.0, 1.0, 0.05, 0.8)
    assert experiment.analytic_power(9.0, 1.0, n, 0.05) == pytest.approx(0.8, abs=0.01)


def test_strata_come_from_the_pre_period_only(df: pd.DataFrame, cfg: config.Config) -> None:
    hh = experiment.households(df, cfg)
    pre = feat.split_trips(
        df, experiment.repeat_seed(cfg.analysis.seed, experiment.EXPERIMENT_STREAM)
    )
    changed = df.copy()
    changed.loc[~pre, "usecoup"] = ~changed.loc[~pre, "usecoup"]
    again = experiment.households(changed, cfg)
    assert hh["stratum"].equals(again["stratum"])
    assert set(hh["stratum"].astype(str)) <= set(experiment.STRATA)


def test_outcome_is_window_net_revenue(df: pd.DataFrame, cfg: config.Config) -> None:
    hh = experiment.households(df, cfg).set_index("household_id")
    pre = feat.split_trips(
        df, experiment.repeat_seed(cfg.analysis.seed, experiment.EXPERIMENT_STREAM)
    )
    expected = df[~pre].groupby("household_id")["net_price"].sum()
    assert hh["net_revenue"].reindex(expected.index).to_numpy() == pytest.approx(
        expected.to_numpy()
    )
    assert len(hh) == df["household_id"].nunique()


def test_stratified_test_finds_a_known_effect() -> None:
    rng = np.random.default_rng(0)
    stratum = np.repeat([0, 1, 2], 2000)
    y = rng.normal(stratum * 10.0, 1.0)
    treated = rng.random(len(y)) < 0.5
    est, p = experiment.stratified_test(y + 0.5 * treated, treated, stratum, 3)
    assert est == pytest.approx(0.5, abs=0.1)
    assert p < 1e-6
    _, p_null = experiment.stratified_test(y, treated, stratum, 3)
    assert p_null > 0.001


def test_simulated_power_matches_the_formula(df: pd.DataFrame, cfg: config.Config) -> None:
    d = experiment.design(df, cfg)
    row = d.sizes.iloc[0]
    assert row["n_per_arm"] > 0
    assert abs(row["power_final"] - 0.8) <= 0.08  # 400 runs: about +-0.04 noise
    assert set(d.strata["stratum"]) == set(experiment.STRATA)
    assert d.power_curve["power"].between(0, 1).all()


def test_design_is_seeded(df: pd.DataFrame, cfg: config.Config) -> None:
    a = experiment.design(df, cfg)
    b = experiment.design(df, cfg)
    pd.testing.assert_frame_equal(a.sizes, b.sizes)


def test_search_n_converges_when_the_formula_is_off() -> None:
    # true variance 1.5x what the formula assumed: the first n is underpowered
    def power_at(n: int) -> float:
        return experiment.analytic_power(9.0 * 1.5, 1.0, n, 0.05)

    n0 = experiment.sample_size(9.0, 1.0, 0.05, 0.8)
    n, power, converged = experiment.search_n(power_at, n0, 0.8, 0.05, 0.005)
    assert converged
    assert n > n0
    assert power == pytest.approx(0.8, abs=0.005)


def test_search_n_reports_failure() -> None:
    _, _, converged = experiment.search_n(lambda n: 0.1, 100, 0.8, 0.05, 0.01)
    assert not converged


def test_stratified_test_equals_ols_with_stratum_dummies() -> None:
    import statsmodels.api as sm

    rng = np.random.default_rng(3)
    stratum = rng.integers(0, 3, 3000)
    treated = np.zeros(3000, dtype=bool)
    for k in range(3):
        idx = np.flatnonzero(stratum == k)
        rng.shuffle(idx)
        treated[idx[: len(idx) // 2]] = True
    y = rng.gamma(2.0, 3.0, 3000) + stratum * 4 + 0.7 * treated
    est, _ = experiment.stratified_test(y, treated, stratum, 3)
    X = np.column_stack([treated, stratum == 1, stratum == 2, np.ones(3000)]).astype(float)
    ols = sm.OLS(y, X).fit()
    assert est == pytest.approx(ols.params[0], abs=0.01)


def test_single_trip_households_are_never(df: pd.DataFrame, cfg: config.Config) -> None:
    hh = experiment.households(df, cfg).set_index("household_id")
    trips = df.groupby("household_id")["trip_id"].nunique()
    single = trips[trips == 1].index
    assert len(single) > 0
    assert (hh.loc[single, "stratum"] == "never").all()
    assert (hh["window_purchases"] > 0).all()


def test_design_is_seeded_in_every_table(df: pd.DataFrame, cfg: config.Config) -> None:
    a = experiment.design(df, cfg)
    b = experiment.design(df, cfg)
    for x, y in [(a.sizes, b.sizes), (a.power_curve, b.power_curve), (a.strata, b.strata)]:
        pd.testing.assert_frame_equal(x, y)
    assert a.facts == b.facts

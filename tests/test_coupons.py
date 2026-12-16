from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from icecream import config, coupons, data
from icecream import features as feat

from .conftest import synthetic_csv


@pytest.fixture
def df() -> pd.DataFrame:
    return feat.prepare(data.parse(synthetic_csv(n_households=200, seed=3)))


@pytest.fixture
def cfg() -> config.Config:
    return config.load().with_overrides(bootstrap=200, mechanical_sims=200)


def test_weighted_median() -> None:
    x = np.array([1.0, 2.0, 3.0, 10.0])
    assert coupons._wmedian(x, np.ones(4)) == np.median(x)  # 2.5, like numpy
    assert coupons._wmedian(x[:3], np.ones(3)) == 2.0
    assert coupons._wmedian(x, np.array([0, 0, 1, 1.0])) == 6.5
    assert coupons._wmedian(x, np.array([3, 0, 1, 1.0])) == 1.0
    assert coupons._wmedian(x, np.array([0, 0, 0, 5.0])) == 10.0
    assert np.isnan(coupons._wmedian(x, np.zeros(4)))


def test_top_share_handles_a_fraction_of_a_household() -> None:
    counts = np.array([6.0, 3.0, 1.0, 0.0])
    w = np.ones(4)
    assert coupons.top_share(counts, w, 0.25) == pytest.approx(0.6)
    assert coupons.top_share(counts, w, 0.5) == pytest.approx(0.9)
    # a household drawn twice (bootstrap) counts twice: 4 household-weights, 16 coupons;
    # the top quarter is one copy of the first household, 6 of the 16 coupons
    assert coupons.top_share(counts, np.array([2.0, 1, 1, 0]), 0.25) == pytest.approx(6 / 16)


def test_estimates_match_plain_calculations(df: pd.DataFrame, cfg: config.Config) -> None:
    s = coupons.summarize(df, cfg).set_index("metric")["estimate"]
    users = df[df["usecoup"].astype(bool)]
    assert s["coupon_rate"] == pytest.approx(df["usecoup"].astype(float).mean())
    assert s["mean_coupon"] == pytest.approx(users["couponper1"].mean())
    assert s["near_free"] == pytest.approx(users["near_free"].mean())
    assert s["coupon_dollars_per_100"] == pytest.approx(100 * df["couponper1"].mean())
    share = df.groupby("household_id")["usecoup"].mean()
    assert s["households_never"] == pytest.approx((share == 0).mean())


def test_intervals_contain_the_estimate_and_are_seeded(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    a = coupons.summarize(df, cfg)
    assert ((a["low"] <= a["estimate"]) & (a["estimate"] <= a["high"])).all()
    pd.testing.assert_frame_equal(a, coupons.summarize(df, cfg))


def test_concentration_curve_runs_from_top_households() -> None:
    df = pd.DataFrame(
        {"household_id": [1, 1, 2, 3], "usecoup": [True, True, True, False], "net_price": 1.0}
    )
    curve = coupons.concentration_curve(df)
    assert curve["coupon_share"].tolist() == pytest.approx([2 / 3, 1.0, 1.0])
    assert curve["household_share"].iloc[-1] == 1.0


def _with_coupon_share(df: pd.DataFrame, share: pd.Series) -> pd.DataFrame:
    out = df.copy()
    users = out["usecoup"].astype(bool)
    out.loc[users, "discount_share"] = share[users]
    out.loc[users, "coupon_per_pint"] = share[users] * out.loc[users, "price_per_pint"]
    return out


def test_a_fixed_share_coupon_is_explained_by_arithmetic(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    rng = np.random.default_rng(0)
    shares = pd.Series(rng.uniform(0.1, 0.5, len(df)), index=df.index)
    link, sims = coupons.mechanical_link(_with_coupon_share(df, shares), cfg)
    assert link["verdict"] == "explained by arithmetic"
    assert len(sims) == cfg.analysis.mechanical_sims


def test_deeper_coupons_on_pricier_items_are_more_than_arithmetic(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    # discount share rises with price: more association than a fixed share gives
    p = df["price_per_pint"]
    shares = 0.05 + 0.4 * (p - p.min()) / (p.max() - p.min())
    link, _ = coupons.mechanical_link(_with_coupon_share(df, shares), cfg)
    assert link["verdict"] == "more than arithmetic"


def test_bootstrap_seed_comes_from_config(df: pd.DataFrame, cfg: config.Config) -> None:
    other = replace(cfg, analysis=replace(cfg.analysis, seed=cfg.analysis.seed + 1))
    assert not coupons.summarize(df, cfg)["low"].equals(coupons.summarize(df, other)["low"])


def test_weights_equal_an_explicit_household_resample(df: pd.DataFrame) -> None:
    """Multinomial weights must give the same statistics as copying households."""
    hh = coupons.household_table(df)
    rng = np.random.default_rng(9)
    counts = rng.multinomial(len(hh), np.full(len(hh), 1 / len(hh)))
    copies = []
    for k, (household, n) in enumerate(zip(hh.index, counts, strict=True)):
        rows = df[df["household_id"] == household]
        copies += [rows.assign(household_id=household * 1000 + j) for j in range(n)]
        del k
    resampled = pd.concat(copies, ignore_index=True)
    position = pd.Series(np.arange(len(hh)), index=hh.index)
    w = counts[position.reindex(df["household_id"]).to_numpy()].astype(float)
    weighted = coupons.Weighted(df, w, hh.assign(w=counts.astype(float)))
    plain = coupons.Weighted(
        resampled,
        np.ones(len(resampled)),
        coupons.household_table(resampled).assign(w=1.0),
    )
    for name, (_, _, fn) in coupons._stats().items():
        assert fn(weighted) == pytest.approx(fn(plain)), name


def test_shallower_coupons_on_pricier_items_are_less_than_arithmetic(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    p = df["price_per_pint"]
    shares = 0.45 - 0.4 * (p - p.min()) / (p.max() - p.min())
    link, _ = coupons.mechanical_link(_with_coupon_share(df, shares), cfg)
    assert link["verdict"] == "less than arithmetic"

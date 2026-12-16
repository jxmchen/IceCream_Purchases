from __future__ import annotations

import pandas as pd

from icecream import data, robustness
from icecream import features as feat

from .conftest import synthetic_csv


def _df() -> pd.DataFrame:
    raw = data.parse(synthetic_csv(n_households=150, seed=8))
    return feat.prepare(pd.concat([raw, raw.iloc[[0, 0]]], ignore_index=True))


def test_dedupe_keeps_one_row_per_trip() -> None:
    df = _df()
    out = robustness._dedupe(df)
    assert out["trip_id"].is_unique
    assert len(out) == df["trip_id"].nunique()


def test_coarse_trips_merge_same_price_and_coupon() -> None:
    df = _df()
    coarse = robustness._coarse_trips(df)
    keys = ["household_id", "priceper1", "couponper1", "size1_descr"]
    assert coarse.groupby(keys)["trip_id"].nunique().max() == 1
    assert coarse["trip_id"].nunique() <= df["trip_id"].nunique()


def test_drop_heavy_removes_the_top_households() -> None:
    df = _df()
    out = robustness._drop_heavy(df)
    counts = df.groupby("household_id").size()
    assert out.groupby("household_id").size().max() <= counts.quantile(0.99)


def test_price_after_coupon() -> None:
    df = _df()
    out = robustness._price_after_coupon(df)
    assert (out["price_per_pint"] <= df["price_per_pint"] + 1e-12).all()


def test_compare_to_main() -> None:
    rows = [
        ("main", "claim: x", "survives; more than arithmetic"),
        ("main", "contrast_at_mean", 5.0),
        ("main", "contrast_at_mean_low", 1.0),
        ("main", "contrast_at_mean_high", 9.0),
        ("main", "auc_low", 0.7),
        ("a", "claim: x", "survives; simulation not re-run"),
        ("a", "contrast_at_mean", -2.0),
        ("a", "contrast_at_mean_low", -5.0),
        ("a", "contrast_at_mean_high", 1.0),
        ("a", "auc_low", 0.6),
        ("b", "claim: x", "reverses; less than arithmetic"),
        ("b", "contrast_at_mean", 6.0),
        ("b", "contrast_at_mean_low", 2.0),
        ("b", "contrast_at_mean_high", 10.0),
        ("b", "auc_low", 0.45),
    ]
    table = pd.DataFrame(rows, columns=["check", "metric", "value"]).assign(description="")
    out = robustness.compare_to_main(table)
    same = {
        (c, m): s
        for c, m, s in zip(out["check"], out["metric"], out["same_conclusion"], strict=True)
    }
    assert same[("a", "claim: x")] is True  # first part compared when not re-run
    assert same[("a", "contrast_at_mean")] is False  # interval now spans zero
    assert same[("a", "auc_low")] is True
    assert same[("b", "claim: x")] is False
    assert same[("b", "contrast_at_mean")] is True
    assert same[("b", "auc_low")] is False
    assert same[("main", "auc_low")] is None


def test_illustrative_checks_never_count_as_changes() -> None:
    table = pd.DataFrame(
        [
            ("main", "claim: x", "survives"),
            ("6 price after coupon", "claim: x", "reverses"),
        ],
        columns=["check", "metric", "value"],
    ).assign(description="", unit="")
    out = robustness.compare_to_main(table)
    assert out["same_conclusion"].isna().all()

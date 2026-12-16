from __future__ import annotations

import pandas as pd
import pytest

from icecream import data, within
from icecream import features as feat

from .conftest import synthetic_csv


@pytest.fixture
def df() -> pd.DataFrame:
    return feat.prepare(data.parse(synthetic_csv(n_households=300, seed=6)))


def test_only_households_with_both_kinds_are_used(df: pd.DataFrame) -> None:
    frame = within.mixed_households(df)
    kinds = frame.groupby("household_id")["usecoup"].nunique()
    assert (kinds == 2).all()
    assert (frame["priceper1"] > 0).all()


def test_fixed_effects_recover_a_within_household_gap(df: pd.DataFrame) -> None:
    shifted = df.copy()
    users = shifted["usecoup"].astype(bool)
    # make coupon purchases exactly 50 cents per pint pricier, on top of household levels
    shifted.loc[users, "price_per_pint"] = shifted.loc[users, "price_per_pint"] + 0.5
    base, _ = within.compare(df)
    moved, facts = within.compare(shifted)
    b = dict(zip(base["outcome"], base["estimate"], strict=True))
    m = dict(zip(moved["outcome"], moved["estimate"], strict=True))
    assert m["price_per_pint"] - b["price_per_pint"] == pytest.approx(50.0)
    assert facts["households"] == within.mixed_households(df)["household_id"].nunique()


def test_fixed_effects_remove_between_household_differences() -> None:
    # households with higher price levels use coupons more often, but within a
    # household a coupon purchase costs the same: pooled shows a gap, FE doesn't
    rows = []
    for h in range(200):
        level = 2.5 + h / 100
        share = 0.1 + 0.6 * h / 200
        for k in range(10):
            use = k < max(1, round(10 * share))
            rows.append(
                {
                    "household_id": h,
                    "priceper1": level + (0.01 if k % 2 else -0.01),
                    "price_per_pint": level + (0.01 if k % 2 else -0.01),
                    "usecoup": use,
                    "quart": False,
                }
            )
    df = pd.DataFrame(rows)
    pooled = df.groupby("usecoup")["price_per_pint"].mean()
    assert pooled[True] - pooled[False] > 0.2
    table, _ = within.compare(df)
    gap = dict(zip(table["outcome"], table["estimate"], strict=True))["price_per_pint"]
    assert abs(gap) < 1.0  # cents

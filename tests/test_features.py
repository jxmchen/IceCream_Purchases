from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from icecream import data, schema
from icecream import features as feat


@pytest.fixture
def df(body: bytes) -> pd.DataFrame:
    raw = data.parse(body)
    # add exact copies (several pints on one trip), as in the real file
    return feat.prepare(pd.concat([raw, raw.iloc[[0, 0, 5]]], ignore_index=True))


def test_price_per_pint_halves_a_quart() -> None:
    raw = pd.DataFrame(
        {
            "size1_descr": ["16.0 MLOZ", "32.0 MLOZ"],
            "priceper1": [3.0, 5.0],
            "couponper1": [0.0, 1.0],
            "usecoup": [False, True],
            "household_income": [40_000, 310_000],
        }
    )
    raw = raw.assign(**dict.fromkeys(set(schema.COLUMNS) - set(raw.columns), 1))
    out = feat.prepare(raw[schema.COLUMNS])
    assert out["price_per_pint"].tolist() == [3.0, 2.5]
    assert out["coupon_per_pint"].tolist() == [0.0, 0.5]
    assert out["net_price"].tolist() == [3.0, 4.0]
    assert np.isnan(out["discount_share"].iloc[0])
    assert out["discount_share"].iloc[1] == pytest.approx(0.2)
    assert out["income_band"].astype(str).tolist() == ["≤ $60k", "≥ $210k"]


def test_every_recorded_bracket_has_a_band() -> None:
    bands = feat.income_band(pd.Series(schema.INCOME_BRACKETS))
    assert bands.notna().all()
    assert bands.is_monotonic_increasing


def test_near_free_uses_the_share(df: pd.DataFrame) -> None:
    expected = df["usecoup"] & (df["couponper1"] >= 0.95 * df["priceper1"])
    assert (df["near_free"] == expected).all()


def test_copies_share_a_trip(df: pd.DataFrame) -> None:
    n = len(df)
    assert df["trip_id"].iloc[n - 3] == df["trip_id"].iloc[0] == df["trip_id"].iloc[n - 2]
    assert df["trip_id"].nunique() == len(df.drop(columns="trip_id").drop_duplicates())


def test_split_keeps_copies_together_and_uses_floor_half(df: pd.DataFrame) -> None:
    first = feat.split_trips(df, seed=1)
    assert (df.groupby("trip_id").apply(lambda g: first[g.index].nunique()) == 1).all()
    trips = df.groupby("household_id")["trip_id"].nunique()
    in_first = df[first].groupby("household_id")["trip_id"].nunique()
    assert in_first.reindex(trips.index, fill_value=0).equals(trips // 2)
    single = trips[trips == 1].index
    assert not first[df["household_id"].isin(single)].any()


def test_split_is_seeded(df: pd.DataFrame) -> None:
    assert feat.split_trips(df, 1).equals(feat.split_trips(df, 1))
    assert not feat.split_trips(df, 1).equals(feat.split_trips(df, 2))


def test_history_features_ignore_target_rows(df: pd.DataFrame) -> None:
    first = feat.split_trips(df, seed=3)
    before = feat.history_features(df, first, prior=0.1, strength=2.0)
    changed = df.copy()
    target = ~first
    # change every input the features could read, on target rows only
    changed.loc[target, "usecoup"] = ~changed.loc[target, "usecoup"]
    changed.loc[target, "price_per_pint"] += 10
    changed.loc[target, "coupon_per_pint"] += 5
    changed.loc[target, "quart"] = ~changed.loc[target, "quart"]
    after = feat.history_features(changed, first, prior=0.1, strength=2.0)
    pd.testing.assert_frame_equal(before, after)


def test_no_trip_is_in_both_halves(df: pd.DataFrame) -> None:
    first = feat.split_trips(df, seed=4)
    assert not set(df.loc[first, "trip_id"]) & set(df.loc[~first, "trip_id"])


def test_a_household_of_copies_counts_as_one_trip() -> None:
    row = {"household_id": 1, "trip_id": 7}
    df = pd.DataFrame([row, row, row])
    assert not feat.split_trips(df, seed=0).any()  # one trip: all of it in the target half


def test_households_get_different_selections(df: pd.DataFrame) -> None:
    first = feat.split_trips(df, seed=5)
    # with a shared ordering, every household would pick its lowest trip ids
    lowest = df.groupby("household_id")["trip_id"].transform(
        lambda t: t.isin(sorted(t.unique())[: t.nunique() // 2])
    )
    assert not first.equals(lowest.astype(bool).rename("first_half"))


def test_misaligned_history_mask_is_refused(df: pd.DataFrame) -> None:
    mask = feat.split_trips(df, seed=1).reset_index(drop=True)
    mask.index = mask.index + 1
    with pytest.raises(ValueError, match="indexed exactly"):
        feat.history_features(df, mask, prior=0.1, strength=2.0)


def test_prior_uses_training_households_only(df: pd.DataFrame) -> None:
    first = feat.split_trips(df, seed=2)
    households = df["household_id"].unique()
    train = pd.Series(households[: len(households) // 2])
    p = feat.history_prior(df, first, train)
    rows = first & df["household_id"].isin(set(train))
    assert p == pytest.approx(df.loc[rows, "usecoup"].mean())
    changed = df.copy()
    test_rows = ~df["household_id"].isin(set(train))
    changed.loc[test_rows, "usecoup"] = True
    assert feat.history_prior(changed, first, train) == p


def test_empty_history_falls_back_to_prior(df: pd.DataFrame) -> None:
    nothing = pd.Series(False, index=df.index)
    fx = feat.history_features(df, nothing, prior=0.25, strength=2.0)
    assert (fx["hist_n"] == 0).all()
    assert fx["hist_empty"].all()
    assert (fx["hist_coupon_rate"] == 0.25).all()
    assert fx["hist_price_per_pint"].isna().all()


def test_coupon_rate_is_shrunk() -> None:
    df = pd.DataFrame(
        {
            "household_id": [1, 1, 1, 1],
            "usecoup": [True, True, False, False],
            "coupon_per_pint": [1.0, 1.0, 0.0, 0.0],
            "price_per_pint": [3.0, 3.0, 3.0, 3.0],
            "quart": [False] * 4,
        }
    )
    hist = pd.Series([True, True, False, False])
    fx = feat.history_features(df, hist, prior=0.1, strength=2.0)
    # two coupons in two history rows: (2 + 2*0.1) / (2 + 2)
    assert fx["hist_coupon_rate"].iloc[2] == pytest.approx(0.55)
    assert fx["hist_n"].iloc[3] == 2

"""Derived columns and the household-history features.

Everything here is a pure function of the data (and a seed), so the CLI,
the tests and the notebook all build features the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema

PINT_OZ = 16.0
# income brackets grouped into four bands (dollars per year), as in the analysis plan
INCOME_BANDS = {
    "≤ $60k": (0, 60_000),
    "$70k-$100k": (70_000, 100_000),
    "$110k-$190k": (110_000, 190_000),
    "≥ $210k": (210_000, 10**9),
}


def prepare(df: pd.DataFrame, *, near_free_share: float = 0.95) -> pd.DataFrame:
    """The purchases with the analysis plan's derived columns added.

    Adds: oz, quart, price_per_pint, coupon_per_pint, net_price, discount_share
    (NaN without a coupon), near_free, income_band and trip_id (identical rows
    of one household share a trip).
    """
    out = df.copy()
    out["oz"] = out["size1_descr"].str.extract(r"^([\d.]+)", expand=False).astype("float64")
    pints = out["oz"] / PINT_OZ
    out["quart"] = out["oz"] == 2 * PINT_OZ
    out["price_per_pint"] = out["priceper1"] / pints
    out["coupon_per_pint"] = out["couponper1"] / pints
    out["net_price"] = out["priceper1"] - out["couponper1"]
    out["discount_share"] = (out["couponper1"] / out["priceper1"]).where(out["usecoup"])
    out["near_free"] = (out["discount_share"] >= near_free_share).fillna(False).astype(bool)
    out["income_band"] = income_band(out["household_income"])
    out["trip_id"] = trip_ids(df)
    return out


def income_band(income: pd.Series) -> pd.Series:
    labels = pd.Series(pd.NA, index=income.index, dtype="object")
    for label, (low, high) in INCOME_BANDS.items():
        labels[(income >= low) & (income <= high)] = label
    if labels.isna().any():
        raise ValueError("an income value falls outside every band")
    return pd.Series(
        pd.Categorical(labels, categories=list(INCOME_BANDS), ordered=True), index=income.index
    )


def trip_ids(df: pd.DataFrame) -> pd.Series:
    """One id per group of identical rows (several copies bought together).

    Copies must stay on one side of any split, or a row's own values would
    appear in its "history".
    """
    ids = df.groupby(schema.COLUMNS, dropna=False, sort=True).ngroup()
    return ids.rename("trip_id")


def split_trips(df: pd.DataFrame, seed: int) -> pd.Series:
    """True for rows in a household's "first half" (history / pre-period).

    Within each household, floor(t / 2) of its t trips go to the first half,
    chosen at random; the rest, and every single-trip household's only trip,
    go to the second half. Copies of a row always move together.
    """
    trips = (
        df[["household_id", "trip_id"]]
        .drop_duplicates()
        .sort_values(["household_id", "trip_id"])
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(seed)
    trips["key"] = rng.random(len(trips))
    trips["rank"] = trips.groupby("household_id")["key"].rank(method="first") - 1
    trips["size"] = trips.groupby("household_id")["trip_id"].transform("size")
    first = trips.loc[trips["rank"] < trips["size"] // 2, "trip_id"]
    return df["trip_id"].isin(set(first)).rename("first_half")


HISTORY_COLUMNS = [
    "hist_n",
    "hist_coupon_rate",
    "hist_coupon_per_pint",
    "hist_price_per_pint",
    "hist_quart_share",
    "hist_empty",
]


def history_features(
    df: pd.DataFrame, is_history: pd.Series, *, prior: float, strength: float
) -> pd.DataFrame:
    """Per-row features built only from the same household's history rows.

    The coupon rate is shrunk toward `prior`: (coupons + strength*prior) /
    (n + strength). Means are NaN for an empty history, flagged by hist_empty.
    Returned for every row of df, indexed like df; callers use them on the
    target (non-history) rows only.
    """
    if not is_history.index.equals(df.index):
        raise ValueError("is_history must be indexed exactly like df")
    hist = df[is_history]
    g = hist.groupby("household_id")
    per_household = pd.DataFrame(
        {
            "hist_n": g.size(),
            "hist_coupons": g["usecoup"].sum(),
            "hist_coupon_per_pint": g["coupon_per_pint"].mean(),
            "hist_price_per_pint": g["price_per_pint"].mean(),
            "hist_quart_share": g["quart"].mean(),
        }
    )
    out = df[["household_id"]].join(per_household, on="household_id")
    out["hist_n"] = out["hist_n"].fillna(0).astype("int64")
    coupons = out.pop("hist_coupons").fillna(0).astype("float64")
    out["hist_coupon_rate"] = (coupons + strength * prior) / (out["hist_n"] + strength)
    out["hist_empty"] = out["hist_n"] == 0
    return out[HISTORY_COLUMNS].astype(
        {c: "float64" for c in HISTORY_COLUMNS if c not in {"hist_n", "hist_empty"}}
    )


def history_prior(df: pd.DataFrame, is_history: pd.Series, train_households: pd.Series) -> float:
    """The prior p: coupon rate over the history items of training households only.

    Recomputed for every fold, so no test household's purchases shape the
    features a model is trained on.
    """
    if not is_history.index.equals(df.index):
        raise ValueError("is_history must be indexed exactly like df")
    rows = is_history & df["household_id"].isin(set(train_households))
    if not rows.any():
        raise ValueError("no training history rows to compute the prior from")
    return float(df.loc[rows, "usecoup"].mean())

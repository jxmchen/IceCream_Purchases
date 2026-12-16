"""Q4: when a household uses a coupon, does it buy differently?

Compares each household with itself: household fixed effects (the within
transformation), among households that made purchases both with and
without a coupon, with standard errors clustered by household.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def mixed_households(df: pd.DataFrame) -> pd.DataFrame:
    """Purchases (excluding $0) of households with both coupon and non-coupon purchases."""
    frame = df[df["priceper1"] > 0].copy()
    frame["usecoup"] = frame["usecoup"].astype(bool)
    frame["quart"] = frame["quart"].astype(float)
    kinds = frame.groupby("household_id")["usecoup"].nunique()
    return frame[frame["household_id"].isin(kinds[kinds == 2].index)].copy()


OUTCOMES = {
    "price_per_pint": ("Price per pint before the coupon", "cents per pint", 100.0),
    "quart": ("Bought the quart size", "percentage points", 100.0),
}


def compare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """The coupon-purchase difference within households, for each outcome.

    The fixed-effects estimate comes from the within transformation (each
    variable minus its household mean), with errors clustered by household;
    demeaning keeps the household dummies out of the small-sample correction.
    """
    frame = mixed_households(df)
    households = frame["household_id"]
    x = frame["usecoup"].astype(float)
    x_within = (x - x.groupby(households).transform("mean")).to_numpy()
    rows = []
    for outcome, (label, unit, scale) in OUTCOMES.items():
        y = frame[outcome].astype(float)
        y_within = (y - y.groupby(households).transform("mean")).to_numpy()
        fit = sm.OLS(y_within, x_within[:, None]).fit(
            cov_type="cluster", cov_kwds={"groups": households.to_numpy()}
        )
        low, high = np.asarray(fit.conf_int()).ravel()
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "unit": unit,
                "estimate": float(np.asarray(fit.params)[0]) * scale,
                "low": float(low) * scale,
                "high": float(high) * scale,
                "p": float(np.asarray(fit.pvalues)[0]),
                # a scale for the estimate, not a counterfactual
                "raw_mean_without_coupon": float(y[~frame["usecoup"]].mean()) * scale,
            }
        )
    facts = {
        "households": int(households.nunique()),
        "purchases": len(frame),
        "coupon_purchases": int(frame["usecoup"].sum()),
    }
    return pd.DataFrame(rows), facts

"""Robustness: do the headline conclusions survive other reasonable choices?

Each pre-registered check (docs/analysis_plan.md, Robustness, plus check 8
from Deviation 4) changes one thing and re-computes the headline numbers:
Q1 point estimates and the mechanical verdict, Model B's discoveries, the
coupon-purchase contrast, the 2020-claim verdicts, and, where the change
touches it, the preferred targeting model's AUC.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from . import coupons, inference, targeting
from .config import Config

Headline = dict[str, Any]


def _q1(df: pd.DataFrame, cfg: Config, *, with_mechanical: bool = True) -> Headline:
    users = df[df["usecoup"].to_numpy(dtype=bool)]
    hh = coupons.household_table(df)
    out: Headline = {
        "coupon_rate": float(df["usecoup"].astype(float).mean()),
        "near_free": float(users["near_free"].mean()) if len(users) else float("nan"),
        "top10_share": coupons.top_share(
            hh["coupons"].to_numpy(dtype=float), np.ones(len(hh)), 0.10
        ),
    }
    if with_mechanical:
        link, _ = coupons.mechanical_link(df, cfg)
        out["mechanical"] = link["verdict"]
        out["observed_slope"] = link["observed_slope"]
    return out


def _q2(df: pd.DataFrame, cfg: Config, mechanical: str, contrast_at: float) -> Headline:
    q2 = inference.fit_models(df, cfg, mechanical, contrast_at)
    mean_contrast = q2.contrasts[q2.contrasts["at"] == "mean"].iloc[0].to_dict()
    out: Headline = {
        "model_b_discoveries": q2.facts["model_b_discoveries"],
        "contrast_at_mean": float(mean_contrast["estimate"]),
        "contrast_at_mean_low": float(mean_contrast["low"]),
        "contrast_at_mean_high": float(mean_contrast["high"]),
    }
    for claim, verdict in zip(q2.claims["claim"], q2.claims["verdict"], strict=True):
        out[f"claim: {claim}"] = verdict
    return out


def _q3(df: pd.DataFrame, cfg: Config, preferred: str) -> Headline:
    cv = targeting.cross_validate(df, cfg, only=[preferred])
    row = cv.summary.iloc[0]
    return {"auc": float(row["auc"]), "auc_low": float(row["auc_low"])}


def _log_price(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price_per_pint"] = np.log1p(out["price_per_pint"])
    return out


def _price_after_coupon(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price_per_pint"] = out["net_price"] / (out["oz"] / 16)
    return out


def _dedupe(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset="trip_id").copy()


def _drop_heavy(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby("household_id").size()
    keep = counts[counts <= counts.quantile(0.99)].index
    return df[df["household_id"].isin(keep)].copy()


def _coarse_trips(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    keys = ["household_id", "priceper1", "couponper1", "size1_descr"]
    out["trip_id"] = out.groupby(keys, sort=True).ngroup()
    return out


# Checks whose "change" is arithmetic by construction: shown, never counted as a change.
# Taking price as after the coupon subtracts coupon_per_pint, a regressor, from the
# outcome, so its coefficient falls by exactly 100 cents and nothing else moves.
ILLUSTRATIVE = {"6 price after coupon"}
# units of the Q2 numbers per check (the log check is in log points x 100, about percent)
UNITS = {"1 log price": "log points x100"}

# name -> (description, data change, re-run Q1?, mechanical sim?, re-run Q2?, re-run Q3?)
CHECKS: dict[str, tuple[str, Callable[[pd.DataFrame], pd.DataFrame], bool, bool, bool, bool]] = {
    "main": ("As analysed", lambda d: d, True, True, True, True),
    "1 log price": ("Model B on log(1 + price per pint)", _log_price, False, False, True, False),
    "2 pints only": ("Quarts removed", lambda d: d[d["oz"] == 16].copy(), True, True, True, True),
    "3 no near-free": (
        "Near-free coupon purchases removed (selects on coupon / price, so partly artefact)",
        lambda d: d[~d["near_free"]].copy(),
        True,
        True,
        True,
        True,
    ),
    "5 no heaviest 1%": (
        "Top 1% of households by purchases removed",
        _drop_heavy,
        True,
        True,
        True,
        True,
    ),
    "6 price after coupon": (
        "Price taken as after the coupon (illustrative: arithmetic by construction)",
        _price_after_coupon,
        False,
        False,
        True,
        False,
    ),
    "7 one row per trip": (
        "Identical copies collapsed (Q3 re-run too, beyond the plan)",
        _dedupe,
        True,
        True,
        True,
        True,
    ),
    "8 coarse trips": (
        "Trips = same household, price, coupon and size (Q3 only)",
        _coarse_trips,
        False,
        False,
        False,
        True,
    ),
}


def run(df: pd.DataFrame, cfg: Config, preferred: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long table (check, metric, value) and the mixed-model comparison (check 4).

    Every check's coupon contrast is evaluated at the main analysis's mean
    coupon per pint, so contrasts compare like for like.
    """
    rows = []
    users = df[df["usecoup"].to_numpy(dtype=bool) & (df["priceper1"] > 0)]
    contrast_at = float(users.dropna(subset=["tvcable"])["coupon_per_pint"].mean())
    main_auc = float("nan")
    for name, (description, change, q1, mech, q2, q3) in CHECKS.items():
        data = change(df)
        run_cfg = cfg
        if name == "1 log price":
            # 5 cents at the median price, in log points x 100 (about percent)
            median = float(df.loc[df["priceper1"] > 0, "price_per_pint"].median())
            run_cfg = cfg.with_overrides(
                small_effect_cents=cfg.analysis.small_effect_cents / median
            )
        values: Headline = {}
        if q1:
            values |= _q1(data, run_cfg, with_mechanical=mech)
        mechanical = values.get("mechanical", "simulation not re-run")
        if q2:
            values |= _q2(data, run_cfg, str(mechanical), contrast_at)
        if q3:
            values |= _q3(data, run_cfg, preferred)
            if name == "main":
                main_auc = float(values["auc"])
            else:
                values["auc_drop"] = main_auc - float(values["auc"])
        for metric, value in values.items():
            rows.append(
                {
                    "check": name,
                    "description": description,
                    "metric": metric,
                    "unit": UNITS.get(name, "") if metric.startswith("contrast") else "",
                    "value": value if isinstance(value, str) else float(value),
                }
            )
    table = pd.DataFrame(rows)
    table["value"] = table["value"].astype(object)
    terms, facts = inference.mixed_model_coupon_terms(df, contrast_at)
    for key, value in facts.items():
        terms[key] = pd.Series(
            ["; ".join(map(str, value)) if isinstance(value, list) else value] * len(terms),
            index=terms.index,
            dtype=object,
        )
    return compare_to_main(table), terms


def compare_to_main(table: pd.DataFrame) -> pd.DataFrame:
    """Adds main's value and whether each check reaches the same conclusion.

    Verdicts: same text. The coupon contrast: same sign and the interval on
    the same side of zero (or both spanning it). AUC: interval above 0.5 in
    both. Other numbers are reported without a yes/no.
    """
    values: dict[tuple[str, str], Any] = {
        (str(c), str(m)): v
        for c, m, v in zip(table["check"], table["metric"], table["value"], strict=True)
    }
    main = {m: v for (c, m), v in values.items() if c == "main"}

    def side(check: str) -> int:
        low = float(values[(check, "contrast_at_mean_low")])
        high = float(values[(check, "contrast_at_mean_high")])
        return 1 if low > 0 else -1 if high < 0 else 0

    same: list[bool | None] = []
    for check, metric, value in zip(table["check"], table["metric"], table["value"], strict=True):
        if metric not in main or check == "main" or check in ILLUSTRATIVE:
            same.append(None)
        elif isinstance(value, str):
            # a verdict whose simulation wasn't re-run is compared on its first part only
            same.append(
                value.split(";")[0] == str(main[metric]).split(";")[0]
                if "not re-run" in value
                else value == main[metric]
            )
        elif metric == "contrast_at_mean":
            same.append(side(check) == side("main"))
        elif metric == "auc_low":
            same.append((float(value) > 0.5) == (float(main[metric]) > 0.5))
        else:
            same.append(None)
    out = table.copy()
    out["main"] = pd.Series([main.get(m) for m in table["metric"]], index=table.index, dtype=object)
    out["same_conclusion"] = pd.Series(same, index=table.index, dtype=object)
    return out

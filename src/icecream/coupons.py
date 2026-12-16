"""Q1: what coupons cost, and how that is spread across households.

Intervals come from a household bootstrap: households are resampled with
replacement, so a household's repeat purchases move together. Rather than
copying rows, each draw gives every household a count (multinomial), and
every statistic is computed with those counts as row weights.

Also here: the "arithmetic only" simulation for the 2020 coupon-value claim.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

Stat = Callable[["Weighted"], float]


@dataclass(frozen=True)
class Weighted:
    """The purchases with one bootstrap draw's row weights."""

    df: pd.DataFrame
    w: np.ndarray  # row weights (household counts)
    households: pd.DataFrame  # one row per household, with its weight in "w"


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    total = w.sum()
    return float((x * w).sum() / total) if total > 0 else float("nan")


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    keep = w > 0
    x, w = x[keep], w[keep]
    if x.size == 0:
        return float("nan")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    cum = np.cumsum(w)
    half = cum[-1] / 2
    k = int(np.searchsorted(cum, half))
    # exactly half the weight at or below x[k]: average with the next value, like np.median
    if np.isclose(cum[k], half) and k + 1 < x.size:
        return float((x[k] + x[k + 1]) / 2)
    return float(x[k])


def _users(s: Weighted) -> tuple[pd.DataFrame, np.ndarray]:
    mask = s.df["usecoup"].to_numpy(dtype=bool)
    return s.df[mask], s.w[mask]


def top_share(coupons: np.ndarray, w: np.ndarray, top: float) -> float:
    """Share of coupon purchases made by the top `top` share of households.

    Households are ranked by their number of coupon purchases; `w` weights
    each household (1 for the data, bootstrap counts otherwise). The cut at
    exactly `top` of the household weight can fall inside a household
    (638.5 of 6,385 here); that household counts in part.
    """
    order = np.argsort(-coupons, kind="stable")
    c, ww = coupons[order], w[order]
    total_hh, total_coupons = ww.sum(), (c * ww).sum()
    if total_coupons == 0:
        return float("nan")
    cum_hh = np.cumsum(ww)
    take = np.clip(top * total_hh - (cum_hh - ww), 0, ww)  # fractional last household
    return float((c * take).sum() / total_coupons)


def _stats() -> dict[str, tuple[str, str, Stat]]:
    return {
        "coupon_rate": (
            "Purchases with a coupon",
            "share",
            lambda s: _wmean(s.df["usecoup"].to_numpy(dtype=float), s.w),
        ),
        "mean_coupon": (
            "Mean coupon value (coupon purchases)",
            "dollars",
            lambda s: _wmean(_users(s)[0]["couponper1"].to_numpy(), _users(s)[1]),
        ),
        "median_coupon": (
            "Median coupon value (coupon purchases)",
            "dollars",
            lambda s: _wmedian(_users(s)[0]["couponper1"].to_numpy(), _users(s)[1]),
        ),
        "median_discount_share": (
            "Median coupon as a share of price",
            "share",
            lambda s: _wmedian(_users(s)[0]["discount_share"].to_numpy(), _users(s)[1]),
        ),
        "near_free": (
            "Coupon purchases that are nearly free",
            "share",
            lambda s: _wmean(_users(s)[0]["near_free"].to_numpy(dtype=float), _users(s)[1]),
        ),
        "mean_net_price": (
            "Mean price after coupon (coupon purchases)",
            "dollars",
            lambda s: _wmean(_users(s)[0]["net_price"].to_numpy(), _users(s)[1]),
        ),
        "coupon_dollars_per_100": (
            "Coupon dollars per 100 purchases",
            "dollars",
            lambda s: 100 * _wmean(s.df["couponper1"].to_numpy(), s.w),
        ),
        "households_never": (
            "Households that never use a coupon",
            "share",
            lambda s: _wmean(
                (s.households["coupon_share"] == 0).to_numpy(dtype=float), s.households["w"]
            ),
        ),
        "households_always": (
            "Households that always use a coupon",
            "share",
            lambda s: _wmean(
                (s.households["coupon_share"] == 1).to_numpy(dtype=float), s.households["w"]
            ),
        ),
        "top10_share": (
            "Coupon purchases made by the top 10% of households",
            "share",
            lambda s: top_share(
                s.households["coupons"].to_numpy(dtype=float), s.households["w"].to_numpy(), 0.10
            ),
        ),
    }


def household_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("household_id", sort=True)
    out = pd.DataFrame(
        {
            "purchases": g.size(),
            "coupons": g["usecoup"].sum().astype("int64"),
            "net_spend": g["net_price"].sum(),
        }
    )
    out["coupon_share"] = out["coupons"] / out["purchases"]
    return out


def summarize(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Each Q1 statistic with a 95% household-bootstrap percentile interval."""
    hh = household_table(df)
    position = pd.Series(np.arange(len(hh)), index=hh.index)
    row_household = position.reindex(df["household_id"]).to_numpy()
    stats = _stats()

    def compute(counts: np.ndarray) -> dict[str, float]:
        s = Weighted(df, counts[row_household].astype(float), hh.assign(w=counts.astype(float)))
        return {name: fn(s) for name, (_, _, fn) in stats.items()}

    estimate = compute(np.ones(len(hh)))
    rng = np.random.default_rng(cfg.analysis.seed)
    draws = pd.DataFrame(
        [
            compute(rng.multinomial(len(hh), np.full(len(hh), 1 / len(hh))))
            for _ in range(cfg.analysis.bootstrap)
        ]
    )
    rows = []
    if draws.isna().any().any():
        raise RuntimeError(f"bootstrap draws with undefined statistics: {draws.isna().sum()}")
    for name, (label, unit, _) in stats.items():
        low, high = np.percentile(draws[name], [2.5, 97.5])
        rows.append(
            {
                "metric": name,
                "label": label,
                "unit": unit,
                "estimate": estimate[name],
                "low": float(low),
                "high": float(high),
            }
        )
    return pd.DataFrame(rows)


def concentration_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative share of coupon purchases against share of households (ranked)."""
    hh = household_table(df).sort_values("coupons", ascending=False, kind="stable")
    return pd.DataFrame(
        {
            "household_share": np.arange(1, len(hh) + 1) / len(hh),
            "coupon_share": hh["coupons"].cumsum().to_numpy() / hh["coupons"].sum(),
        }
    )


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc**2).sum())


def mechanical_link(df: pd.DataFrame, cfg: Config) -> tuple[dict[str, float | str], np.ndarray]:
    """Is the price-coupon slope more than arithmetic? (analysis plan, Q1)

    Observed: OLS slope of price per pint on coupon per pint among coupon
    purchases. Simulated: the same, after giving each purchase a discount
    share drawn at random from the observed shares, independent of price.
    """
    users = df[df["usecoup"].to_numpy(dtype=bool)]
    price = users["price_per_pint"].to_numpy()
    shares = users["discount_share"].to_numpy()
    observed = _slope(users["coupon_per_pint"].to_numpy(), price)
    rng = np.random.default_rng(cfg.analysis.seed + 1)
    sims = np.array(
        [
            _slope(rng.choice(shares, size=shares.size, replace=True) * price, price)
            for _ in range(cfg.analysis.mechanical_sims)
        ]
    )
    low, high = np.percentile(sims, [2.5, 97.5])
    verdict = (
        "explained by arithmetic"
        if low <= observed <= high
        else "more than arithmetic"
        if observed > high
        else "less than arithmetic"
    )
    return (
        {
            "observed_slope": observed,
            "simulated_low": float(low),
            "simulated_median": float(np.median(sims)),
            "simulated_high": float(high),
            "verdict": verdict,
            "coupon_purchases": len(users),
        },
        sims,
    )

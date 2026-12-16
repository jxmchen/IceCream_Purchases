"""Q5: the randomized coupon test that would answer the causal question.

There are no dates, so each household's trips are split at random in half:
the first half plays the pre-period (it defines the strata), the second the
test window (it defines the outcome, net revenue per household). Sample
sizes come from the pooled within-stratum variance and are checked by
simulation, as the analysis plan sets out.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import features as feat
from .config import Config
from .splits import repeat_seed

__all__ = [
    "EXPERIMENT_STREAM",
    "STRATA",
    "Design",
    "analytic_power",
    "design",
    "households",
    "pooled_within_variance",
    "repeat_seed",
    "sample_size",
    "simulate_power",
    "stratified_test",
]

STRATA = ["never", "sometimes", "always"]
# the experiment's own seed stream, apart from the CV repeats (0..repeats-1)
EXPERIMENT_STREAM = 900


def _pre(df: pd.DataFrame, cfg: Config) -> pd.Series:
    return feat.split_trips(df, repeat_seed(cfg.analysis.seed, EXPERIMENT_STREAM))


def households(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per household: stratum (pre-period half) and outcome (window half).

    The window half always holds at least one trip (ceil(t/2) of t), so no
    household has zero window purchases; a household whose pre half is empty
    (a single trip) counts as "never".
    """
    pre = _pre(df, cfg)
    ids = pd.Index(sorted(df["household_id"].unique()), name="household_id")
    pre_rate = df[pre].groupby("household_id")["usecoup"].mean().reindex(ids).to_numpy(dtype=float)
    stratum = np.select(
        [np.isnan(pre_rate) | (pre_rate == 0), pre_rate == 1], ["never", "always"], "sometimes"
    )
    window = df[~pre].groupby("household_id")
    out = pd.DataFrame(
        {
            "stratum": pd.Categorical(stratum, categories=STRATA),
            "net_revenue": window["net_price"].sum().reindex(ids, fill_value=0.0),
            "coupon_dollars": window["couponper1"].sum().reindex(ids, fill_value=0.0),
            "window_purchases": window.size().reindex(ids, fill_value=0),
            "window_coupons": window["usecoup"].sum().reindex(ids, fill_value=0),
        },
        index=ids,
    )
    return out.reset_index()


def pooled_within_variance(hh: pd.DataFrame) -> float:
    groups = hh.groupby("stratum", observed=True)["net_revenue"]
    num = (groups.var(ddof=1) * (groups.size() - 1)).sum()
    return float(num / (len(hh) - groups.ngroups))


def sample_size(sigma2: float, effect: float, alpha: float, power: float) -> int:
    """Households per arm for a two-sided test: 2 (z_{1-a/2} + z_power)^2 s^2 / d^2."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * z**2 * sigma2 / effect**2))


def analytic_power(sigma2: float, effect: float, n: int, alpha: float) -> float:
    se = np.sqrt(2 * sigma2 / n)
    return float(stats.norm.cdf(effect / se - stats.norm.ppf(1 - alpha / 2)))


def stratified_test(
    y: np.ndarray, treated: np.ndarray, stratum: np.ndarray, n_strata: int
) -> tuple[float, float]:
    """Stratified difference in means (weights = stratum size) and its z p-value."""
    estimate, variance, total = 0.0, 0.0, len(y)
    for s in range(n_strata):
        in_s = stratum == s
        t, c = y[in_s & treated], y[in_s & ~treated]
        if len(t) < 2 or len(c) < 2:
            continue
        w = in_s.sum() / total
        estimate += w * (t.mean() - c.mean())
        variance += w**2 * (t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    z = estimate / np.sqrt(variance)
    return float(estimate), float(2 * stats.norm.sf(abs(z)))


def search_n(
    power_at: Callable[[int], float], n: int, power: float, alpha: float, tolerance: float
) -> tuple[int, float, bool]:
    """Re-size n until simulated power is within tolerance of the target.

    Under the normal approximation power = Phi(sqrt(n) k - z_a), so the n
    that hits the target from an achieved power p is
    n * ((z_a + z_target) / (z_a + z_p))^2. Six tries at most; the third
    value says whether it got there.
    """
    za, zt = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    achieved = power_at(n)
    for _ in range(6):
        if abs(achieved - power) <= tolerance:
            return n, achieved, True
        zp = stats.norm.ppf(min(max(achieved, 0.001), 0.999))
        n = max(2, int(np.ceil(n * ((za + zt) / max(za + zp, 0.1)) ** 2)))
        achieved = power_at(n)
    return n, achieved, abs(achieved - power) <= tolerance


def simulate_power(
    hh: pd.DataFrame, effect: float, n_per_arm: int, cfg: Config, rng: np.random.Generator
) -> float:
    """Share of simulated experiments that reject at alpha.

    Each run draws 2n households with replacement, randomizes half of each
    stratum to treatment, adds the effect to treated outcomes and runs the
    planned stratified test.
    """
    y_all = hh["net_revenue"].to_numpy()
    s_all = hh["stratum"].cat.codes.to_numpy()
    rejections = 0
    for _ in range(cfg.experiment.power_sims):
        pick = rng.integers(0, len(hh), size=2 * n_per_arm)
        y, s = y_all[pick], s_all[pick]
        treated = np.zeros(len(pick), dtype=bool)
        for k in range(len(STRATA)):
            idx = np.flatnonzero(s == k)
            rng.shuffle(idx)
            treated[idx[: len(idx) // 2]] = True
        y = y + effect * treated
        _, p = stratified_test(y, treated, s, len(STRATA))
        rejections += p < cfg.experiment.alpha
    return rejections / cfg.experiment.power_sims


@dataclass(frozen=True)
class Design:
    sizes: pd.DataFrame
    power_curve: pd.DataFrame
    strata: pd.DataFrame
    facts: dict[str, Any]


def design(df: pd.DataFrame, cfg: Config) -> Design:
    e = cfg.experiment
    hh = households(df, cfg)
    sigma2 = pooled_within_variance(hh)
    sigma2_all = float(hh["net_revenue"].var(ddof=1))
    mean = float(hh["net_revenue"].mean())
    rows = []
    for i, effect in enumerate(e.effects):
        # one random stream per effect, so each result doesn't depend on the others
        rng = np.random.default_rng([repeat_seed(cfg.analysis.seed, EXPERIMENT_STREAM + 1), i])
        n = sample_size(sigma2, effect, e.alpha, e.power)
        simulated = simulate_power(hh, effect, n, cfg, rng)
        final_n, final_power, searched, converged = n, simulated, False, True
        if abs(simulated - e.power) > e.power_tolerance:
            # skewed spending can make the normal formula off: search n by simulation
            searched = True

            def power_at(m: int, eff: float = effect, r: np.random.Generator = rng) -> float:
                return simulate_power(hh, eff, m, cfg, r)

            final_n, final_power, converged = search_n(
                power_at,
                n,
                e.power,
                e.alpha,
                e.power_tolerance,
            )
        rows.append(
            {
                "effect": effect,
                "effect_share_of_mean": effect / mean,
                "n_per_arm": n,
                "n_per_arm_unstratified": sample_size(sigma2_all, effect, e.alpha, e.power),
                "simulated_power": simulated,
                "searched": searched,
                "n_per_arm_final": final_n,
                "power_final": final_power,
                "search_converged": converged,
            }
        )
    grid = np.unique(np.geomspace(500, 200_000, 60).astype(int))
    curve = pd.DataFrame(
        [
            {"effect": eff, "n_per_arm": n, "power": analytic_power(sigma2, eff, int(n), e.alpha)}
            for eff in e.effects
            for n in grid
        ]
    )
    strata = (
        hh.groupby("stratum", observed=False)
        .agg(
            households=("net_revenue", "size"),
            mean_net_revenue=("net_revenue", "mean"),
            sd_net_revenue=("net_revenue", "std"),
            coupon_dollars=("coupon_dollars", "mean"),
            coupon_purchase_share=("window_coupons", "sum"),
            window_purchases=("window_purchases", "sum"),
        )
        .reset_index()
    )
    strata["coupon_purchase_share"] = strata["coupon_purchase_share"] / strata["window_purchases"]
    strata["stratum"] = strata["stratum"].astype(str)
    facts = {
        "households": len(hh),
        "mean_net_revenue": mean,
        "sd_within_strata": float(np.sqrt(sigma2)),
        "sd_overall": float(np.sqrt(sigma2_all)),
        "coupon_dollars_per_household": float(hh["coupon_dollars"].mean()),
        "coupon_purchase_share": float(hh["window_coupons"].sum() / hh["window_purchases"].sum()),
        "never_with_empty_pre": int(
            (
                hh["stratum"].eq("never")
                & ~hh["household_id"].isin(df.loc[_pre(df, cfg), "household_id"])
            ).sum()
        ),
    }
    return Design(pd.DataFrame(rows), curve, strata, facts)

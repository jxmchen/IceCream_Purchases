"""Q2: the 2020 regression reproduced, corrected, and its claims judged.

Model A is the 2020 model as it was (log price per item, ordinary standard
errors). Model B fixes it: price per pint in dollars, coupon per pint,
income bands, and standard errors clustered by household. The 2020 claims
are then labelled by the rule fixed in docs/analysis_plan.md.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf

from .config import Config
from .features import INCOME_BANDS
from .schema import BASE_FLAVOR

DEMOGRAPHICS = (
    "C(region, Treatment('East')) + married + C(race, Treatment('white')) + hispanic_origin"
    " + microwave + dishwasher + sfh + internet + tvcable"
)
FLAVOR = f"C(flavor_descr, Treatment('{BASE_FLAVOR}'))"
MODEL_A = (
    f"y ~ {FLAVOR} + size1_descr + household_income + household_size + usecoup + couponper1"
    f" + {DEMOGRAPHICS}"
)
BAND = f"C(income_band, Treatment('{next(iter(INCOME_BANDS))}'))"
MODEL_B = (
    f"price_per_pint ~ {FLAVOR} + size1_descr + {BAND} + household_size + usecoup"
    f" + coupon_per_pint + {DEMOGRAPHICS}"
)
MODEL_B_LINEAR_INCOME = MODEL_B.replace(BAND, "income_100k")


def model_frame(df: pd.DataFrame, *, drop_zero_price: bool) -> pd.DataFrame:
    """Plain dtypes for formulas; rows with missing cable TV dropped (as R did)."""
    out = df.dropna(subset=["tvcable"]).copy()
    if drop_zero_price:
        out = out[out["priceper1"] > 0]
    for col in ["usecoup", "married", "hispanic_origin", "microwave", "dishwasher", "sfh"]:
        out[col] = out[col].astype(bool)
    out["internet"] = out["internet"].astype(bool)
    out["tvcable"] = out["tvcable"].astype(bool)
    for col in ["flavor_descr", "size1_descr", "region", "race"]:
        out[col] = out[col].astype(str)
    out["income_band"] = out["income_band"].astype(str)
    out["income_100k"] = out["household_income"] / 100_000
    out["y"] = np.log1p(out["priceper1"])
    return out


def benjamini_hochberg(pvalues: pd.Series, q: float) -> tuple[float, pd.Series]:
    """The BH cutoff (largest p with p_(k) <= q k / m) and which tests pass it.

    With no p-value passing, the cutoff is 0 and nothing is a discovery.
    """
    p = pvalues.to_numpy(dtype=float)
    m = p.size
    order = np.sort(p)
    passing = order <= q * np.arange(1, m + 1) / m
    cutoff = float(order[passing].max()) if passing.any() else 0.0
    return cutoff, pd.Series(passing.any() & (p <= cutoff), index=pvalues.index)


def _label(term: str) -> str:
    """'C(flavor_descr, Treatment('VAN'))[T.PHISH FOOD]' -> 'flavor: PHISH FOOD'."""
    if term.startswith("C("):
        var = term[2:].split(",")[0].split(")")[0]
        level = term.split("[T.")[-1].rstrip("]")
        return f"{var.replace('_descr', '')}: {level}"
    if "[T." in term:
        var, level = term.split("[T.")
        level = level.rstrip("]")
        return var if level == "True" else f"{var}: {level}"
    return term


def coefficient_table(fit: object, q: float, *, scale: float = 1.0) -> tuple[pd.DataFrame, float]:
    params = fit.params.drop("Intercept")  # type: ignore[attr-defined]
    se = fit.bse.drop("Intercept")  # type: ignore[attr-defined]
    p = fit.pvalues.drop("Intercept")  # type: ignore[attr-defined]
    ci = fit.conf_int().drop("Intercept")  # type: ignore[attr-defined]
    cutoff, discovery = benjamini_hochberg(p, q)
    table = pd.DataFrame(
        {
            "term": params.index,
            "label": [_label(t) for t in params.index],
            "estimate": params.to_numpy() * scale,
            "se": se.to_numpy() * scale,
            "low": ci[0].to_numpy() * scale,
            "high": ci[1].to_numpy() * scale,
            "p": p.to_numpy(),
            "discovery": discovery.to_numpy(),
        }
    )
    return table, cutoff


@dataclass(frozen=True)
class Q2:
    model_a: pd.DataFrame
    model_b: pd.DataFrame
    claims: pd.DataFrame
    diagnostics: pd.DataFrame  # fitted and residuals of Model B
    facts: dict[str, float | int | str]
    contrasts: pd.DataFrame  # coupon purchase vs none, at typical coupon sizes


def fit_models(
    df: pd.DataFrame, cfg: Config, mechanical_verdict: str, contrast_at: float | None = None
) -> Q2:
    q = cfg.analysis.fdr_q
    a_frame = model_frame(df, drop_zero_price=False)
    fit_a = smf.ols(MODEL_A, a_frame).fit()
    table_a, cut_a = coefficient_table(fit_a, q)

    b_frame = model_frame(df, drop_zero_price=True)
    cluster = {"groups": b_frame["household_id"].to_numpy()}
    fit_b = smf.ols(MODEL_B, b_frame).fit(cov_type="cluster", cov_kwds=cluster)
    table_b, cut_b = coefficient_table(fit_b, q, scale=100.0)  # cents per pint
    fit_lin = smf.ols(MODEL_B_LINEAR_INCOME, b_frame).fit(cov_type="cluster", cov_kwds=cluster)

    fit_b_iid = smf.ols(MODEL_B, b_frame).fit()
    _, iid_discovery = benjamini_hochberg(fit_b_iid.pvalues.drop("Intercept"), q)

    contrasts = coupon_contrasts(fit_b, b_frame, contrast_at)
    claims = judge_claims(table_a, table_b, fit_lin, cfg, mechanical_verdict, contrasts)
    cv_r2 = grouped_cv_r2(b_frame, cfg)
    diagnostics = pd.DataFrame(
        {"fitted": fit_b.fittedvalues.to_numpy(), "residual": fit_b.resid.to_numpy()}
    )
    facts: dict[str, float | int | str] = {
        "model_a_rows": int(fit_a.nobs),
        "model_a_terms": len(table_a),
        "model_a_cutoff": cut_a,
        "model_a_discoveries": int(table_a["discovery"].sum()),
        "report_2020_cutoff": 0.02041,
        "report_2020_discoveries": 46,
        "model_b_rows": int(fit_b.nobs),
        "model_b_households": int(b_frame["household_id"].nunique()),
        "model_b_terms": len(table_b),
        "model_b_cutoff": cut_b,
        "model_b_discoveries": int(table_b["discovery"].sum()),
        "model_b_discoveries_unclustered": int(iid_discovery.sum()),
        "model_b_r2": float(fit_b.rsquared),
        "model_b_cv_r2": cv_r2,
        "median_price_per_pint": float(b_frame["price_per_pint"].median()),
    }
    facts["mechanical_verdict_used"] = mechanical_verdict
    return Q2(table_a, table_b, claims, diagnostics, facts, contrasts)


def coupon_contrasts(
    fit: object, frame: pd.DataFrame, at_mean: float | None = None
) -> pd.DataFrame:
    """A coupon purchase vs a purchase without one, in cents per pint.

    coupon_per_pint is 0 whenever no coupon is used, so the usecoup
    coefficient alone is the gap at a $0 coupon, which never happens.
    The meaningful comparison adds the coupon-value slope at a real coupon
    size: usecoup + b * c, for c the mean and the median coupon per pint
    among coupon purchases (household-clustered, normal-based intervals).
    at_mean fixes the "mean" c, so robustness checks compare like for like.
    """
    users = frame.loc[frame["usecoup"], "coupon_per_pint"]
    names = list(fit.params.index)  # type: ignore[attr-defined]
    rows = []
    mean = float(users.mean()) if at_mean is None else at_mean
    for at, c in [("mean", mean), ("median", float(users.median()))]:
        weights = np.zeros(len(names))
        weights[names.index("usecoup[T.True]")] = 1.0
        weights[names.index("coupon_per_pint")] = c
        test = fit.t_test(weights)  # type: ignore[attr-defined]
        low, high = np.asarray(test.conf_int()).ravel()
        rows.append(
            {
                "at": at,
                "coupon_per_pint": c,
                "estimate": float(np.asarray(test.effect).ravel()[0]) * 100,
                "low": float(low) * 100,
                "high": float(high) * 100,
                "p": float(np.asarray(test.pvalue).ravel()[0]),
            }
        )
    return pd.DataFrame(rows)


def grouped_cv_r2(frame: pd.DataFrame, cfg: Config) -> float:
    """Model B's out-of-household R²: fit on some households, predict others."""
    from .splits import grouped_folds

    y, X = patsy.dmatrices(MODEL_B, frame, return_type="dataframe", NA_action="raise")
    yv, Xv = y.to_numpy().ravel(), X.to_numpy()
    households = frame.loc[X.index, "household_id"].reset_index(drop=True)
    pred = np.empty_like(yv)
    for f in grouped_folds(households, folds=cfg.analysis.folds, repeats=1, seed=cfg.analysis.seed):
        beta, *_ = np.linalg.lstsq(Xv[f.train], yv[f.train], rcond=None)
        pred[f.test] = Xv[f.test] @ beta
    return float(1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())


# (claim, stated 2020 sign, Model B term, unit of the effect)
CLAIMS = [
    ("Using a coupon lowers the price", -1, "usecoup[T.True]", "cents per pint"),
    (
        "A bigger coupon goes with a higher price",
        +1,
        "coupon_per_pint",
        "cents per pint, per $1 of coupon per pint",
    ),
    ("Bigger households pay less", -1, "household_size", "cents per pint, per extra person"),
    ("Higher income pays more", +1, "income_100k", "cents per pint, per $100k"),
    ("Households with a microwave pay less", -1, "microwave[T.True]", "cents per pint"),
]
MODEL_A_TERMS = {
    "usecoup[T.True]": "usecoup[T.True]",
    "coupon_per_pint": "couponper1",
    "household_size": "household_size",
    "income_100k": "household_income",
    "microwave[T.True]": "microwave[T.True]",
}


def _verdict(sign: int, estimate: float, discovery: bool, small_cents: float) -> str:
    if not discovery:
        return "noise"
    if np.sign(estimate) != sign:
        return "reverses"
    return "survives, but small" if abs(estimate) < small_cents else "survives"


def judge_claims(
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
    fit_linear_income: object,
    cfg: Config,
    mechanical_verdict: str,
    contrasts: pd.DataFrame,
) -> pd.DataFrame:
    small = cfg.analysis.small_effect_cents
    b = {c: table_b.set_index("term")[c].to_dict() for c in ["estimate", "low", "high", "p"]}
    b_discovery = dict(zip(table_b["term"], table_b["discovery"], strict=True))
    a_estimate = dict(zip(table_a["term"], table_a["estimate"], strict=True))
    rows = []
    for claim, sign, term, unit in CLAIMS:
        if term == "income_100k":
            fit = fit_linear_income
            est = float(fit.params[term]) * 100  # type: ignore[attr-defined]
            low, high = (fit.conf_int().loc[term] * 100).tolist()  # type: ignore[attr-defined]
            p = float(fit.pvalues[term])  # type: ignore[attr-defined]
            discovery = p < 0.05
            rule = "p < 0.05 (single pre-specified test)"
        else:
            est, low, high, p = (float(b[c][term]) for c in ["estimate", "low", "high", "p"])
            discovery = bool(b_discovery[term])
            rule = "Benjamini-Hochberg discovery"
        verdict = _verdict(sign, est, discovery, small)
        if term == "coupon_per_pint":
            verdict = f"{verdict}; {mechanical_verdict}"
        rows.append(
            {
                "claim": claim,
                "stated_sign": "+" if sign > 0 else "-",
                "sign_in_2020_model": "+" if a_estimate[MODEL_A_TERMS[term]] > 0 else "-",
                "term": term,
                "unit": unit,
                "estimate": est,
                "low": low,
                "high": high,
                "p": p,
                "rule": rule,
                "detail": _contrast_detail(contrasts) if term == "usecoup[T.True]" else "",
                "verdict": verdict,
            }
        )
    flavors = table_b[table_b["term"].str.startswith("C(flavor_descr")]
    found = flavors[flavors["discovery"]]
    a_flavors = table_a[table_a["term"].str.startswith("C(flavor_descr")]
    rows.append(
        {
            "claim": "Flavors change the price, compared with vanilla",
            "stated_sign": "±",
            "sign_in_2020_model": "",
            "term": "flavor terms",
            "unit": "cents per pint",
            "estimate": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "p": float(flavors["p"].min()),
            "rule": "at least one flavor is a Benjamini-Hochberg discovery",
            "detail": f"2020 model: {int(a_flavors['discovery'].sum())} flavor discoveries. "
            + (
                f"Model B: {len(found)} of {len(flavors)} flavors are discoveries;"
                f" their effects range from {found['estimate'].min():+.1f}"
                f" to {found['estimate'].max():+.1f} cents per pint"
                if len(found)
                else f"Model B: none of {len(flavors)} flavors is a discovery"
            ),
            "verdict": "survives" if len(found) else "noise",
        }
    )
    return pd.DataFrame(rows)


def _contrast_detail(contrasts: pd.DataFrame) -> str:
    parts = [
        f"at the {r.at} coupon (${r.coupon_per_pint:.2f}/pint) a coupon purchase is"
        f" {r.estimate:+.1f} cents per pint [{r.low:+.1f}, {r.high:+.1f}]"
        for r in contrasts.itertuples()
    ]
    return (
        "The coefficient alone is the gap at a $0 coupon; "
        + "; ".join(parts)
        + " compared with a purchase without one."
    )


def mixed_model_coupon_terms(
    df: pd.DataFrame, at_mean: float | None = None
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Robustness: Model B's coupon terms with a household random intercept.

    Returns the terms (cents per pint) and fit facts: whether the optimizer
    converged, the warnings it raised, the variance components, and the
    coupon-purchase contrast at the mean coupon (at_mean, if given). A random
    intercept mixes within- and between-household variation, so this is a
    different estimand from Model B, not only different standard errors.
    """
    frame = model_frame(df, drop_zero_price=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = smf.mixedlm(MODEL_B, frame, groups=frame["household_id"]).fit(reml=True)
    messages = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    terms = ["usecoup[T.True]", "coupon_per_pint"]
    ci = fit.conf_int().loc[terms] * 100
    users = frame.loc[frame["usecoup"], "coupon_per_pint"]
    c = float(users.mean()) if at_mean is None else at_mean
    # usecoup + c * coupon_per_pint, its variance from the coefficient covariance
    # (MixedLM's t_test can't handle the variance-component parameter)
    cov = fit.cov_params().loc[terms, terms].to_numpy()
    weights = np.array([1.0, c])
    estimate = float(weights @ fit.params[terms].to_numpy())
    se = float(np.sqrt(weights @ cov @ weights))
    clow, chigh = (estimate - 1.959964 * se) * 100, (estimate + 1.959964 * se) * 100
    facts_out: dict[str, object] = {
        "converged": bool(fit.converged),
        "warnings": messages,
        "household_variance": float(np.asarray(fit.cov_re).ravel()[0]),
        "residual_variance": float(fit.scale),
        "contrast_at_mean": estimate * 100,
        "contrast_at_mean_low": float(clow),
        "contrast_at_mean_high": float(chigh),
        "contrast_coupon_per_pint": c,
    }
    return pd.DataFrame(
        {
            "term": terms,
            "estimate": fit.params[terms].to_numpy() * 100,
            "low": ci[0].to_numpy(),
            "high": ci[1].to_numpy(),
            "p": fit.pvalues[terms].to_numpy(),
        }
    ), facts_out

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from icecream import config, data, inference
from icecream import features as feat

from .conftest import needs_real_data, synthetic_csv


def test_bh_matches_statsmodels() -> None:
    rng = np.random.default_rng(1)
    p = pd.Series(np.concatenate([rng.uniform(0, 0.01, 10), rng.uniform(0, 1, 50)]))
    cutoff, found = inference.benjamini_hochberg(p, 0.05)
    expected, *_ = multipletests(p, alpha=0.05, method="fdr_bh")
    assert found.tolist() == expected.tolist()
    assert cutoff == p[found].max()


def test_bh_with_nothing_passing() -> None:
    cutoff, found = inference.benjamini_hochberg(pd.Series([0.5, 0.9, 0.7]), 0.05)
    assert cutoff == 0.0
    assert not found.any()


@pytest.mark.parametrize(
    ("term", "label"),
    [
        ("C(flavor_descr, Treatment('VAN'))[T.PHISH FOOD]", "flavor: PHISH FOOD"),
        ("C(region, Treatment('East'))[T.South]", "region: South"),
        ("usecoup[T.True]", "usecoup"),
        ("size1_descr[T.32.0 MLOZ]", "size1_descr: 32.0 MLOZ"),
        ("coupon_per_pint", "coupon_per_pint"),
    ],
)
def test_labels(term: str, label: str) -> None:
    assert inference._label(term) == label


@pytest.mark.parametrize(
    ("sign", "estimate", "discovery", "verdict"),
    [
        (-1, -30.0, True, "survives"),
        (-1, -3.0, True, "survives, but small"),
        (+1, -9.0, True, "reverses"),
        (+1, -1.0, True, "reverses"),  # a small reversal is still a reversal
        (+1, 40.0, False, "noise"),
    ],
)
def test_verdict_rule(sign: int, estimate: float, discovery: bool, verdict: str) -> None:
    assert inference._verdict(sign, estimate, discovery, small_cents=5.0) == verdict


def test_models_run_on_synthetic_data() -> None:
    df = feat.prepare(data.parse(synthetic_csv(n_households=300, seed=2)))
    q2 = inference.fit_models(df, config.load(), "explained by arithmetic")
    assert len(q2.claims) == 6
    assert q2.claims["verdict"].iloc[1].endswith("explained by arithmetic")
    assert q2.facts["model_b_rows"] == len(df[df["priceper1"] > 0].dropna(subset=["tvcable"]))
    # cents: Model B estimates are 100x the dollar coefficients
    assert q2.model_b["estimate"].abs().max() > 1


def test_zero_prices_stay_in_model_a_only() -> None:
    df = feat.prepare(data.parse(synthetic_csv(n_households=40, seed=4)))
    df.loc[df.index[0], ["priceper1", "price_per_pint"]] = 0.0
    a = inference.model_frame(df, drop_zero_price=False)
    b = inference.model_frame(df, drop_zero_price=True)
    assert len(a) - len(b) == 1


@needs_real_data
def test_reproduces_the_2020_cutoff() -> None:
    cfg = config.load()
    df = feat.prepare(data.load(cfg))
    q2 = inference.fit_models(df, cfg, "more than arithmetic")
    assert q2.facts["model_a_terms"] == 67
    assert q2.facts["model_a_cutoff"] == pytest.approx(0.02041, abs=5e-6)
    assert q2.facts["model_a_discoveries"] == 44


def _fit(df: pd.DataFrame) -> inference.Q2:
    return inference.fit_models(df, config.load(), "less than arithmetic")


@pytest.fixture
def synth() -> pd.DataFrame:
    return feat.prepare(data.parse(synthetic_csv(n_households=300, seed=2)))


def test_coupon_contrast_adds_the_slope_at_a_real_coupon(synth: pd.DataFrame) -> None:
    q2 = _fit(synth)
    b = dict(zip(q2.model_b["term"], q2.model_b["estimate"], strict=True))
    for at, c, est, low, high in q2.contrasts[
        ["at", "coupon_per_pint", "estimate", "low", "high"]
    ].itertuples(index=False):
        expected = b["usecoup[T.True]"] + b["coupon_per_pint"] * c
        assert est == pytest.approx(expected), at
        assert low < est < high
    assert "gap at a $0 coupon" in q2.claims["detail"].iloc[0]


def test_income_is_judged_alone_and_coupon_value_carries_the_mechanical_verdict(
    synth: pd.DataFrame,
) -> None:
    claims = {
        str(r["term"]): {k: str(v) for k, v in r.items()}
        for r in _fit(synth).claims.to_dict("records")
    }
    assert claims["income_100k"]["rule"].startswith("p < 0.05")
    assert claims["coupon_per_pint"]["verdict"].endswith("; less than arithmetic")
    assert claims["flavor terms"]["sign_in_2020_model"] == ""
    assert "flavor discoveries" in claims["flavor terms"]["detail"]


def test_grouped_cv_r2_is_below_in_sample(synth: pd.DataFrame) -> None:
    q2 = _fit(synth)
    assert float(q2.facts["model_b_cv_r2"]) < float(q2.facts["model_b_r2"])


def test_grouped_cv_refuses_missing_values(synth: pd.DataFrame) -> None:
    frame = inference.model_frame(synth, drop_zero_price=True)
    frame.loc[frame.index[0], "household_size"] = np.nan
    with pytest.raises(Exception, match="missing"):
        inference.grouped_cv_r2(frame, config.load())


def test_mixed_model_reports_convergence(synth: pd.DataFrame) -> None:
    terms, facts = inference.mixed_model_coupon_terms(synth)
    assert list(terms["term"]) == ["usecoup[T.True]", "coupon_per_pint"]
    assert isinstance(facts["converged"], bool)
    assert isinstance(facts["warnings"], list)

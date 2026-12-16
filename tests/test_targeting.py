from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from icecream import config, data, registry, targeting
from icecream import features as feat
from icecream.splits import repeat_seed

from .conftest import synthetic_csv


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return feat.prepare(data.parse(synthetic_csv(n_households=300, seed=5)))


@pytest.fixture(scope="module")
def cfg() -> config.Config:
    return config.load().with_overrides(repeats=2, folds=3)


@pytest.fixture(scope="module")
def cv(df: pd.DataFrame, cfg: config.Config) -> targeting.CVResult:
    return targeting.cross_validate(df, cfg)


def test_lift_of_a_constant_score_is_one() -> None:
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    assert targeting.lift(y, np.full(10, 0.3), 0.1) == pytest.approx(1.0)
    assert targeting.lift(y, np.full(10, 0.3), 0.2) == pytest.approx(1.0)


def test_lift_of_a_perfect_score() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.linspace(1, 0, 10)
    assert targeting.lift(y, score, 0.2) == pytest.approx(5.0)  # 100% vs 20%
    assert targeting.lift(y, score, 0.1) == pytest.approx(5.0)


def test_lift_shares_ties_at_the_cut() -> None:
    y = np.array([1, 0, 1, 0])
    score = np.array([0.9, 0.5, 0.5, 0.1])
    # top half: the 0.9 row plus half the expected positives of the two tied rows
    assert targeting.lift(y, score, 0.5) == pytest.approx(((1 + 0.5) / 2) / 0.5)


def test_corrected_interval_matches_the_formula() -> None:
    values = np.array([0.70, 0.72, 0.68, 0.71, 0.69, 0.73])
    j, folds = len(values), 5
    se = np.sqrt((1 / j + 1 / (folds - 1)) * values.var(ddof=1))
    half = 2.570581836614739 * se  # t(0.975, df=5)
    low, high = targeting.corrected_interval(values, folds=folds)
    assert (low, high) == pytest.approx((values.mean() - half, values.mean() + half))


def test_lift_with_a_fractional_cut_and_ties() -> None:
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    score = np.array([0.9, 0.8, 0.8, 0.8, 0.2, 0.2, 0.1, 0.1])
    # top 30% = 2.4 rows: the 0.9 row, then 1.4 of the three rows tied at 0.8 (1 positive in 3)
    expected = ((1 + 1.4 * (1 / 3)) / 2.4) / (3 / 8)
    assert targeting.lift(y, score, 0.3) == pytest.approx(expected)


def test_lift_without_positives_is_undefined() -> None:
    assert np.isnan(targeting.lift(np.zeros(5), np.arange(5.0), 0.2))


def test_corrected_interval_is_wider_than_naive() -> None:
    values = np.array([0.70, 0.72, 0.68, 0.71, 0.69, 0.73])
    low, high = targeting.corrected_interval(values, folds=5)
    naive = 2.571 * values.std(ddof=1) / np.sqrt(len(values))
    assert high - low > 2 * naive
    assert low < values.mean() < high


def test_preferred_rule_prefers_the_simpler_model_within_the_margin() -> None:
    names = [m[0] for m in targeting.MODELS]
    summary = pd.DataFrame({"model": names, "auc": [0.5, 0.55, 0.553, 0.78, 0.784]})
    assert targeting.choose(summary, 0.005) == "logistic, + history"
    assert targeting.choose(summary, 0.0) == "boosting, + history"
    flat = summary.assign(auc=[0.5, 0.502, 0.503, 0.503, 0.504])
    assert targeting.choose(flat, 0.005) == "base rate"


def test_missing_cable_tv_is_its_own_category(df: pd.DataFrame) -> None:
    gappy = df.copy()
    gappy["tvcable"] = gappy["tvcable"].astype("boolean")
    gappy.loc[gappy.index[:3], "tvcable"] = pd.NA
    X = targeting.feature_frame(gappy)
    assert (X["tvcable"].iloc[:3] == "missing").all()
    assert set(X["tvcable"]) <= {"True", "False", "missing"}


def test_cv_scores_every_model_on_the_same_target_rows(
    cv: targeting.CVResult, cfg: config.Config
) -> None:
    rows = cv.predictions.groupby("model")["row"].apply(lambda r: tuple(sorted(r)))
    assert len(set(rows)) == 1
    assert cv.folds.groupby("model").size().eq(cfg.analysis.repeats * cfg.analysis.folds).all()


def test_cv_never_scores_a_history_row(
    df: pd.DataFrame, cv: targeting.CVResult, cfg: config.Config
) -> None:
    for r in range(cfg.analysis.repeats):
        history = feat.split_trips(df, repeat_seed(cfg.analysis.seed, r))
        scored = cv.predictions.loc[cv.predictions["repeat"] == r, "row"]
        assert not history.loc[scored].any()


def test_cv_prior_comes_from_training_households(
    df: pd.DataFrame, cv: targeting.CVResult, cfg: config.Config
) -> None:
    history = feat.split_trips(df, repeat_seed(cfg.analysis.seed, 0))
    first = cv.folds[(cv.folds["repeat"] == 0) & (cv.folds["fold"] == 0)].iloc[0]
    test_households = set(
        cv.predictions.loc[
            (cv.predictions["repeat"] == 0) & (cv.predictions["fold"] == 0), "household_id"
        ]
    )
    train = pd.Series(sorted(set(df["household_id"]) - test_households))
    assert first["prior"] == pytest.approx(feat.history_prior(df, history, train))
    # and the test households' own data can't move it
    changed = df.copy()
    changed.loc[changed["household_id"].isin(test_households), "usecoup"] = True
    assert feat.history_prior(changed, history, train) == pytest.approx(first["prior"])


def test_cv_is_deterministic(df: pd.DataFrame, cfg: config.Config, cv: targeting.CVResult) -> None:
    again = targeting.cross_validate(df, cfg)
    pd.testing.assert_frame_equal(cv.summary, again.summary)


def test_base_rate_has_auc_half(cv: targeting.CVResult) -> None:
    base = cv.summary.set_index("model").loc["base rate"]
    assert base["auc"] == 0.5
    assert base["lift_10"] == pytest.approx(1.0)


def test_differences_are_paired(cv: targeting.CVResult, cfg: config.Config) -> None:
    d = targeting.differences(cv.folds, cfg, "base rate").set_index("model")
    s = cv.summary.set_index("model")["auc"]
    assert d.loc["logistic, + history", "difference"] == pytest.approx(
        s["logistic, + history"] - s["base rate"]
    )


def test_calibration_and_importance_run(
    df: pd.DataFrame, cv: targeting.CVResult, cfg: config.Config
) -> None:
    cal = targeting.calibration(cv.predictions, "logistic, + history")
    assert cal["predicted"].between(0, 1).all()
    imp = targeting.importance(df, cfg, "logistic, + history")
    assert set(imp["feature"]) == set(targeting.FEATURE_SETS["history"])


def test_scores_line_up_with_households_in_any_row_order(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    model = targeting.fit_final(df, cfg, "logistic, + history")
    shuffled = df.sample(frac=1.0, random_state=0)
    scores = model.score_households(shuffled)
    assert scores["household_id"].is_monotonic_increasing
    counts = df.groupby("household_id").size()
    assert (scores.set_index("household_id")["purchases"] == counts).all()
    pd.testing.assert_frame_equal(scores, model.score_households(df))


def test_subgroup_aucs_are_reported(cv: targeting.CVResult) -> None:
    row = cv.summary.set_index("model").loc["logistic, + history"]
    for metric in ["auc_empty_history", "auc_with_history", "auc_household_level"]:
        assert 0 <= row[metric] <= 1


def test_a_failed_save_keeps_the_shipped_model(
    df: pd.DataFrame, cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = targeting.fit_final(df, cfg, "logistic, + history")
    registry.save(model, {"shipped": True, "run": 1})

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m, pytest.raises(OSError, match="disk full"):
        m.setattr("skops.io.dump", broken)
        registry.save(model, {"shipped": True, "run": 2})
    assert registry.load_card()["run"] == 1
    assert isinstance(registry.load(), targeting.CouponPropensity)
    assert not list(registry.model_dir().parent.glob("*.part-*"))


def test_shipped_model_round_trips_and_scores(df: pd.DataFrame, cfg: config.Config) -> None:
    model = targeting.fit_final(df, cfg, "logistic, + history")
    registry.save(model, {"shipped": True})
    loaded = registry.load()
    scores = loaded.score_households(df)
    assert scores["household_id"].is_unique
    assert len(scores) == df["household_id"].nunique()
    assert scores["coupon_propensity"].between(0, 1).all()
    pd.testing.assert_frame_equal(scores, model.score_households(df))


def test_history_raises_the_score_of_habitual_coupon_users(
    df: pd.DataFrame, cfg: config.Config
) -> None:
    model = targeting.fit_final(df, cfg, "logistic, + history")
    scores = model.score_households(df).set_index("household_id")["coupon_propensity"]
    share = df.groupby("household_id")["usecoup"].mean()
    assert scores[share > 0.5].mean() > scores[share == 0].mean()


def test_card_only_when_not_shipped() -> None:
    registry.save(None, {"shipped": False, "reason": "AUC interval touches 0.5"})
    assert registry.load_card()["shipped"] is False
    with pytest.raises(FileNotFoundError, match=r"touches 0\.5"):
        registry.load()


def test_untrusted_types_are_refused(df: pd.DataFrame, cfg: config.Config) -> None:
    model = targeting.fit_final(df, cfg, "logistic, + history")
    registry.save(model, {"shipped": True})
    original = registry.TRUSTED
    try:
        registry.TRUSTED = original - {"icecream.targeting.CouponPropensity"}
        with pytest.raises(registry.UntrustedModelError):
            registry.load()
    finally:
        registry.TRUSTED = original


def test_boosting_models_round_trip_too(df: pd.DataFrame, cfg: config.Config) -> None:
    model = targeting.fit_final(df, cfg, "boosting, + history")
    registry.save(model, {"shipped": True})
    pd.testing.assert_frame_equal(registry.load().score_households(df), model.score_households(df))


def test_cross_validate_only_named_models(df: pd.DataFrame, cfg: config.Config) -> None:
    one = targeting.cross_validate(df, cfg, only=["logistic, + history"])
    assert list(one.summary["model"]) == ["logistic, + history"]
    with pytest.raises(ValueError, match="unknown models"):
        targeting.cross_validate(df, cfg, only=["neural net"])

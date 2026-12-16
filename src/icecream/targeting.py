"""Q3: who uses coupons, and can a seller target them?

Each repeat splits every household's trips into a history half and a
target half (features.split_trips), then runs GroupKFold by household over
the target rows. In each fold the history prior comes from training
households only, every model is a scikit-learn Pipeline fitted on training
households only, and all models are scored on the same test target rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import features as feat
from .config import Config
from .splits import grouped_folds, repeat_seed

CATEGORICAL = [
    "income_band",
    "region",
    "married",
    "race",
    "hispanic_origin",
    "microwave",
    "dishwasher",
    "sfh",
    "internet",
    "tvcable",
]
NUMERIC = ["household_size"]
HISTORY = [c for c in feat.HISTORY_COLUMNS if c != "hist_empty"]
FEATURE_SETS = {
    "demographics": CATEGORICAL + NUMERIC,
    "history": [*CATEGORICAL, *NUMERIC, *HISTORY, "hist_empty"],
}
# simplest first: the preferred-model rule picks the earliest model within the margin
MODELS = [
    ("base rate", "demographics", "base"),
    ("logistic, demographics", "demographics", "logistic"),
    ("boosting, demographics", "demographics", "boosting"),
    ("logistic, + history", "history", "logistic"),
    ("boosting, + history", "history", "boosting"),
]


def feature_frame(df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model inputs: categories as strings (missing cable TV is its own level)."""
    out = pd.DataFrame(index=df.index)
    for col in CATEGORICAL:
        out[col] = df[col].astype("object").where(df[col].notna(), "missing").astype(str)
    out["household_size"] = df["household_size"].astype("float64")
    if history is not None:
        for col in HISTORY:
            out[col] = history[col].astype("float64")
        out["hist_empty"] = history["hist_empty"].astype("float64")
    return out


def build(kind: str, feature_set: str, cfg: Config) -> Pipeline | BaseEstimator:
    t = cfg.targeting
    numeric = [c for c in FEATURE_SETS[feature_set] if c not in CATEGORICAL]
    if kind == "base":
        return DummyClassifier(strategy="prior")
    if kind == "logistic":
        prep = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", drop=None), CATEGORICAL),
                (
                    "num",
                    Pipeline(
                        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                    ),
                    numeric,
                ),
            ]
        )
        # scikit-learn 1.10 replaces C with alpha = 1 / C (same penalty)
        model = LogisticRegression(alpha=1 / t.logistic_c, max_iter=5000, random_state=0)
        return Pipeline([("prep", prep), ("model", model)])
    if kind == "boosting":
        prep = ColumnTransformer(
            [
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    CATEGORICAL,
                ),
                ("num", "passthrough", numeric),
            ]
        )
        model = HistGradientBoostingClassifier(
            learning_rate=t.boosting_learning_rate,
            max_iter=t.boosting_iterations,
            early_stopping=False,
            categorical_features=list(range(len(CATEGORICAL))),
            random_state=0,
        )
        return Pipeline([("prep", prep), ("model", model)])
    raise ValueError(f"unknown model kind {kind}")


def lift(y: np.ndarray, score: np.ndarray, top: float) -> float:
    """Coupon rate in the top `top` share of rows by score, over the overall rate.

    Ties at the cut are shared out in proportion (the expected lift under
    random tie-breaking), so a constant score has lift exactly 1.
    """
    n = len(y)
    if n == 0 or y.sum() == 0:
        return float("nan")
    k = top * n
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    cut = s[min(int(np.ceil(k)) - 1, n - 1)]
    above = s > cut
    tied = s == cut
    taken = above.sum()
    positives = yy[above].sum() + (k - taken) * yy[tied].mean()
    return float((positives / k) / y.mean())


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def fold_metrics(
    y: np.ndarray,
    score: np.ndarray,
    households: np.ndarray,
    lift_at: tuple[float, ...],
    empty_history: np.ndarray | None = None,
) -> dict[str, float]:
    """Metrics on one test fold.

    With empty_history given, also the AUC separately for rows whose
    household has no history (new customers) and for the rest, and a
    household-level AUC (did the household use any coupon in its target
    half, against its mean score).
    """
    per_household = pd.Series(households).map(pd.Series(households).value_counts())
    out = {
        "auc": float(roc_auc_score(y, score)),
        "auc_household_weighted": float(
            roc_auc_score(y, score, sample_weight=1 / per_household.to_numpy())
        ),
        "average_precision": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
    }
    for top in lift_at:
        out[f"lift_{round(top * 100)}"] = lift(y, score, top)
    if empty_history is not None:
        out["auc_empty_history"] = _auc(y[empty_history], score[empty_history])
        out["auc_with_history"] = _auc(y[~empty_history], score[~empty_history])
        by_household = pd.DataFrame({"h": households, "y": y, "s": score}).groupby("h")
        out["auc_household_level"] = _auc(
            by_household["y"].max().to_numpy(), by_household["s"].mean().to_numpy()
        )
    return out


@dataclass(frozen=True)
class CVResult:
    folds: pd.DataFrame  # one row per model x repeat x fold
    predictions: pd.DataFrame  # out-of-fold scores on target rows
    summary: pd.DataFrame  # one row per model, with corrected intervals
    preferred: str
    ship: bool


def _prepare_repeat(df: pd.DataFrame, cfg: Config, r: int) -> tuple[pd.Series, pd.DataFrame]:
    is_history = feat.split_trips(df, repeat_seed(cfg.analysis.seed, r))
    target = df[~is_history]
    return is_history, target


def cross_validate(df: pd.DataFrame, cfg: Config, only: list[str] | None = None) -> CVResult:
    """All models (or just those named in `only`, for robustness re-runs)."""
    a, t = cfg.analysis, cfg.targeting
    if only is not None and (unknown := set(only) - {m[0] for m in MODELS}):
        raise ValueError(f"unknown models: {sorted(unknown)}")
    models = [m for m in MODELS if only is None or m[0] in only]
    fold_rows: list[dict[str, Any]] = []
    preds: list[pd.DataFrame] = []
    for r in range(a.repeats):
        is_history, target = _prepare_repeat(df, cfg, r)
        y_all = target["usecoup"].to_numpy(dtype=bool).astype(int)
        households = target["household_id"].reset_index(drop=True)
        for f in grouped_folds(households, folds=a.folds, repeats=1, seed=repeat_seed(a.seed, r)):
            train_households = households.iloc[f.train].unique()
            prior = feat.history_prior(df, is_history, pd.Series(train_households))
            hist = feat.history_features(df, is_history, prior=prior, strength=t.history_prior).loc[
                target.index
            ]
            X = feature_frame(target, hist).reset_index(drop=True)
            y_train, y_test = y_all[f.train], y_all[f.test]
            for name, feature_set, kind in models:
                cols = FEATURE_SETS[feature_set]
                model = build(kind, feature_set, cfg)
                model.fit(X.iloc[f.train][cols], y_train)
                score = model.predict_proba(X.iloc[f.test][cols])[:, 1]
                fold_rows.append(
                    {
                        "model": name,
                        "repeat": r,
                        "fold": f.fold,
                        "test_rows": len(f.test),
                        "test_households": int(households.iloc[f.test].nunique()),
                        "prior": prior,
                        **fold_metrics(
                            y_test,
                            score,
                            households.iloc[f.test].to_numpy(),
                            t.lift_at,
                            X.iloc[f.test]["hist_empty"].to_numpy(dtype=bool),
                        ),
                    }
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "model": name,
                            "repeat": r,
                            "fold": f.fold,
                            "row": target.index[f.test],
                            "household_id": households.iloc[f.test].to_numpy(),
                            "y": y_test,
                            "score": score,
                        }
                    )
                )
    folds = pd.DataFrame(fold_rows)
    summary = summarize(folds, cfg)
    if only is not None:
        name = summary["model"].iloc[0]
        low = float(summary["auc_low"].iloc[0])
        return CVResult(folds, pd.concat(preds, ignore_index=True), summary, name, low > 0.5)
    preferred = choose(summary, t.same_model_margin)
    low = dict(zip(summary["model"], summary["auc_low"], strict=True))[preferred]
    return CVResult(
        folds,
        pd.concat(preds, ignore_index=True),
        summary,
        preferred,
        ship=preferred != "base rate" and low > t.ship_auc_floor,
    )


def corrected_interval(values: np.ndarray, folds: int, level: float = 0.95) -> tuple[float, float]:
    """Nadeau-Bengio corrected repeated-CV t interval for a mean over folds.

    Variance inflated by (1/J + n_test/n_train), with the ratio counted in
    households: 1 / (folds - 1).
    """
    j = len(values)
    mean = float(np.mean(values))
    if j < 2:
        return mean, mean
    var = float(np.var(values, ddof=1))
    se = np.sqrt((1 / j + 1 / (folds - 1)) * var)
    half = float(stats.t.ppf(0.5 + level / 2, df=j - 1)) * se
    return mean - half, mean + half


def summarize(folds: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    metrics = [
        c
        for c in folds.columns
        if c not in {"model", "repeat", "fold", "test_rows", "test_households", "prior"}
    ]
    for name, *_ in MODELS:
        m = folds[folds["model"] == name]
        if m.empty:
            continue
        row: dict[str, Any] = {"model": name}
        for metric in metrics:
            row[metric] = float(m[metric].mean(skipna=True))
        row["auc_low"], row["auc_high"] = corrected_interval(
            m["auc"].to_numpy(), cfg.analysis.folds
        )
        rows.append(row)
    return pd.DataFrame(rows)


def choose(summary: pd.DataFrame, margin: float) -> str:
    """Best mean AUC, unless a simpler model (earlier in MODELS) is within `margin`."""
    auc = dict(zip(summary["model"], summary["auc"], strict=True))
    best = max(auc.values())
    for name, *_ in MODELS:
        if auc[name] >= best - margin:
            return name
    raise AssertionError("unreachable")


def differences(folds: pd.DataFrame, cfg: Config, against: str) -> pd.DataFrame:
    """AUC of each model minus `against`, paired by fold, with corrected intervals."""
    base = folds[folds["model"] == against].set_index(["repeat", "fold"])["auc"]
    rows = []
    for name, *_ in MODELS:
        if name == against:
            continue
        other = folds[folds["model"] == name].set_index(["repeat", "fold"])["auc"]
        diff = (other - base).to_numpy()
        low, high = corrected_interval(diff, cfg.analysis.folds)
        rows.append(
            {
                "model": name,
                "versus": against,
                "difference": float(diff.mean()),
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows)


def calibration(predictions: pd.DataFrame, model: str, bins: int = 10) -> pd.DataFrame:
    """Observed coupon rate against mean predicted probability, by decile of score.

    Uses repeat 0's out-of-fold predictions (the ones saved with the results).
    """
    p = predictions[(predictions["model"] == model) & (predictions["repeat"] == 0)]
    observed, predicted = calibration_curve(p["y"], p["score"], n_bins=bins, strategy="quantile")
    return pd.DataFrame({"predicted": predicted, "observed": observed, "model": model})


def importance(df: pd.DataFrame, cfg: Config, model_name: str) -> pd.DataFrame:
    """Permutation importance (AUC drop) of the model's inputs on repeat 0's test folds."""
    _, feature_set, kind = next(m for m in MODELS if m[0] == model_name)
    a, t = cfg.analysis, cfg.targeting
    is_history, target = _prepare_repeat(df, cfg, 0)
    y_all = target["usecoup"].to_numpy(dtype=bool).astype(int)
    households = target["household_id"].reset_index(drop=True)
    cols = FEATURE_SETS[feature_set]
    drops = []
    for f in grouped_folds(households, folds=a.folds, repeats=1, seed=repeat_seed(a.seed, 0)):
        prior = feat.history_prior(df, is_history, pd.Series(households.iloc[f.train].unique()))
        hist = feat.history_features(df, is_history, prior=prior, strength=t.history_prior)
        X = feature_frame(target, hist.loc[target.index]).reset_index(drop=True)[cols]
        model = build(kind, feature_set, cfg).fit(X.iloc[f.train], y_all[f.train])
        result = permutation_importance(
            model,
            X.iloc[f.test],
            y_all[f.test],
            scoring="roc_auc",
            n_repeats=5,
            random_state=a.seed,
        )
        drops.append(result.importances_mean)
    mean = np.mean(drops, axis=0)
    spread = np.std(drops, axis=0, ddof=1) if len(drops) > 1 else np.zeros(len(cols))
    return (
        pd.DataFrame({"feature": cols, "auc_drop": mean, "fold_sd": spread})
        .sort_values("auc_drop", ascending=False)
        .reset_index(drop=True)
    )


class CouponPropensity(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """The shipped model: scores households from their past purchases.

    Wraps the fitted pipeline with what scoring needs: which feature set it
    uses and the history prior and shrinkage it was trained with.
    """

    def __init__(
        self,
        pipeline: Any = None,
        feature_set: str = "demographics",
        prior: float = 0.0,
        strength: float = 0.0,
    ) -> None:
        self.pipeline = pipeline
        self.feature_set = feature_set
        self.prior = prior
        self.strength = strength

    def score_households(self, purchases: pd.DataFrame) -> pd.DataFrame:
        """One score per household (sorted by id): P(its next purchase uses a coupon).

        All of a household's given purchases count as its history. In
        validation, history was about 40% of a household's trips, so a
        household with more purchases here gets a less-shrunk, more extreme
        score than any the cross-validation measured (see the model card).
        """
        df = purchases
        everything = pd.Series(True, index=df.index)
        hist = feat.history_features(df, everything, prior=self.prior, strength=self.strength)
        one = df.sort_values("household_id", kind="stable").groupby("household_id").head(1)
        X = feature_frame(one, hist.loc[one.index])[FEATURE_SETS[self.feature_set]]
        sizes = df.groupby("household_id").size()
        return pd.DataFrame(
            {
                "household_id": one["household_id"].to_numpy(),
                "purchases": one["household_id"].map(sizes).to_numpy(),
                "coupon_propensity": self.pipeline.predict_proba(X)[:, 1],
            }
        ).reset_index(drop=True)


def history_sizes(df: pd.DataFrame, cfg: Config) -> dict[str, float]:
    """History items per household: as validated (repeat 0) vs as served (all purchases)."""
    is_history = feat.split_trips(df, repeat_seed(cfg.analysis.seed, 0))
    validated = (
        df[is_history]
        .groupby("household_id")
        .size()
        .reindex(df["household_id"].unique(), fill_value=0)
    )
    served = df.groupby("household_id").size()
    return {
        "validated_empty_share": float((validated == 0).mean()),
        "validated_median": float(validated.median()),
        "validated_max": float(validated.max()),
        "served_median": float(served.median()),
        "served_max": float(served.max()),
    }


def fit_final(df: pd.DataFrame, cfg: Config, model_name: str) -> CouponPropensity:
    """The preferred model refit on every household (repeat 0's history split)."""
    _, feature_set, kind = next(m for m in MODELS if m[0] == model_name)
    is_history, target = _prepare_repeat(df, cfg, 0)
    households = pd.Series(df["household_id"].unique())
    prior = feat.history_prior(df, is_history, households)
    hist = feat.history_features(df, is_history, prior=prior, strength=cfg.targeting.history_prior)
    X = feature_frame(target, hist.loc[target.index])[FEATURE_SETS[feature_set]]
    pipeline = build(kind, feature_set, cfg).fit(X, target["usecoup"].to_numpy(dtype=bool))
    return CouponPropensity(pipeline, feature_set, prior, cfg.targeting.history_prior)

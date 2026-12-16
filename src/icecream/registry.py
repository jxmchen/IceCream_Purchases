"""Save and load the shipped coupon-propensity model, with its model card.

The model is stored with skops, not pickle: loading checks every type in
the file against an explicit allow-list, so a tampered file can't run
arbitrary code. The card (card.json) records what the model is for, how it
was validated, and its limits; the report turns it into docs/model_card.md.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import skops.io as sio

from . import config
from .targeting import CouponPropensity
from .tracking import _jsonable

NAME = "coupon_propensity"
# Types a saved model may contain beyond skops' own defaults. Many sklearn types
# below are trusted by skops already; listing them keeps the review explicit.
TRUSTED = {
    "icecream.targeting.CouponPropensity",
    "sklearn.compose._column_transformer.ColumnTransformer",
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn._loss.link.LogitLink",
    "sklearn._loss.link.Interval",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn._loss._loss.CyHalfBinomialLoss",
    "sklearn.impute._base.SimpleImputer",
    "sklearn.linear_model._logistic.LogisticRegression",
    "sklearn.pipeline.Pipeline",
    "sklearn.preprocessing._encoders.OneHotEncoder",
    "sklearn.preprocessing._encoders.OrdinalEncoder",
    "sklearn.preprocessing._data.StandardScaler",
    "numpy.dtype",
    "builtins.slice",
    # gradient boosting stores functools.partial(check_array, ...); skops audits the
    # wrapped function as its own node, so a partial loads only if its function is
    # trusted (listed here or trusted by skops by default)
    "functools.partial",
    "sklearn.utils.validation.check_array",
}


class UntrustedModelError(RuntimeError):
    """The model file contains types outside the allow-list."""


def model_dir() -> Path:
    return config.DATA_DIR / "models" / NAME


def save(model: CouponPropensity | None, card: dict[str, Any]) -> Path:
    """Writes card.json, and model.skops if a model is shipped (None: card only).

    Built in a temporary folder and swapped in at the end, so a failed save
    leaves the previously shipped model and card untouched.
    """
    path = model_dir()
    tag = uuid.uuid4().hex[:8]
    tmp = path.with_name(f"{path.name}.part-{tag}")
    tmp.mkdir(parents=True)
    try:
        card = {
            **card,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "versions": {p: metadata.version(p) for p in ["scikit-learn", "skops", "numpy"]},
        }
        if model is not None:
            sio.dump(model, tmp / "model.skops")
            untrusted = set(sio.get_untrusted_types(file=tmp / "model.skops")) - TRUSTED
            if untrusted:
                raise UntrustedModelError(f"add these types to TRUSTED after review: {untrusted}")
        (tmp / "card.json").write_text(
            json.dumps(_jsonable(card), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = path.with_name(f"{path.name}.old-{tag}")
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)
    return path


def load_card() -> dict[str, Any]:
    path = model_dir() / "card.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run icecream train` first")
    card: dict[str, Any] = json.loads(path.read_text())
    return card


def load() -> CouponPropensity:
    card = load_card()
    path = model_dir() / "model.skops"
    if not card.get("shipped") or not path.exists():
        raise FileNotFoundError(f"no model was shipped: {card.get('reason', 'see card.json')}")
    untrusted = set(sio.get_untrusted_types(file=path)) - TRUSTED
    if untrusted:
        raise UntrustedModelError(f"{path} contains untrusted types: {sorted(untrusted)}")
    model = sio.load(path, trusted=sorted(TRUSTED & set(sio.get_untrusted_types(file=path))))
    if not isinstance(model, CouponPropensity):
        raise UntrustedModelError(f"{path} doesn't hold a CouponPropensity model")
    return model

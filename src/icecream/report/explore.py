"""Exploratory charts and tables for the notebook (light theme, same style as the README)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ..features import INCOME_BANDS
from ..store import Results
from .figures import LIGHT, Theme, _dot_whisker, _figure, _label, _save, _span, _title, _zero


def price_chart(df: pd.DataFrame, out_dir: Path, theme: Theme = LIGHT) -> Path:
    prices = df.loc[df["priceper1"] > 0, "price_per_pint"]
    median = float(prices.median())
    with _figure(theme, height=3.6) as (fig, ax):
        ax.hist(
            prices.clip(upper=8), bins=64, color=theme.blue, edgecolor=theme.surface, linewidth=0.5
        )
        ax.axvline(median, color=theme.text_secondary, linewidth=1.5, linestyle=(0, (4, 3)))
        _label(ax, theme, f"Median ${median:.2f}", (median, ax.get_ylim()[1] * 0.92))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Price per pint before the coupon, dollars (above $8 shown at $8)")
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        _title(ax, theme, "Most pints sell for $2.50 to $4.50", "Price per pint, all purchases")
        return _save(fig, out_dir, "explore_price", theme)


def trips_chart(df: pd.DataFrame, out_dir: Path, theme: Theme = LIGHT) -> Path:
    trips = df.groupby("household_id")["trip_id"].nunique()
    bins = [*range(1, 10), 10]
    counts = [(trips == b).mean() for b in bins[:-1]] + [(trips >= 10).mean()]
    labels = [str(b) for b in bins[:-1]] + ["10+"]
    with _figure(theme, height=3.6) as (fig, ax):
        x = np.arange(len(labels))
        ax.bar(x, counts, width=0.7, color=theme.blue)
        for xi, c in zip(x, counts, strict=True):
            _label(
                ax,
                theme,
                f"{c:.0%}",
                (float(xi), float(c)),
                xytext=(0, 4),
                ha="center",
                va="bottom",
            )
        ax.set_xticks(x, labels)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Shopping trips per household")
        _title(
            ax,
            theme,
            "Almost half the households appear on one trip only",
            "Share of households by number of trips (a trip = identical rows bought together)",
        )
        return _save(fig, out_dir, "explore_trips", theme)


def flavors_chart(df: pd.DataFrame, out_dir: Path, theme: Theme = LIGHT, top: int = 12) -> Path:
    share = df["flavor_descr"].value_counts(normalize=True).head(top)
    y = np.arange(len(share))[::-1]
    with _figure(theme, height=4.4) as (fig, ax):
        ax.barh(y, share.to_numpy(), height=0.62, color=theme.blue)
        for yi, v in zip(y, share.to_numpy(), strict=True):
            _label(ax, theme, f"{v:.1%}", (float(v), float(yi)))
        ax.set_yticks(y, share.index.tolist())
        ax.set_xlim(0, float(share.max()) * 1.15)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Share of purchases")
        _title(ax, theme, f"The {top} most bought flavors", "Flavor codes as in the data")
        return _save(fig, out_dir, "explore_flavors", theme)


def coupon_rate_chart(df: pd.DataFrame, out_dir: Path, theme: Theme = LIGHT) -> Path:
    """Coupon rate by income band and region; raw rates, no adjustment (that is Q2's job)."""
    rows = []
    for column, order in [("income_band", INCOME_BANDS), ("region", None)]:
        groups = df.groupby(column, observed=True)["usecoup"]
        rates = groups.mean()
        sizes = groups.size()
        keys = list(order) if order else sorted(rates.index)
        for key in keys:
            if key in rates.index:
                name = "Income" if column == "income_band" else "Region"
                rows.append((f"{name}: {key} (n = {sizes[key]:,})", float(rates[key])))
    y = np.arange(len(rows))[::-1]
    overall = float(df["usecoup"].mean())
    with _figure(theme, height=4.0) as (fig, ax):
        ax.barh(y, [r[1] for r in rows], height=0.62, color=theme.blue)
        for yi, (_, v) in zip(y, rows, strict=True):
            _label(
                ax,
                theme,
                f"{v:.1%}",
                (v, yi),
                bbox={"facecolor": theme.surface, "edgecolor": "none", "pad": 1},
                zorder=4,
            )
        ax.axvline(overall, color=theme.text_secondary, linewidth=1.5, linestyle=(0, (4, 3)))
        _label(
            ax,
            theme,
            f"All purchases {overall:.1%}",
            (overall, len(rows) - 0.4),
            color=theme.text_secondary,
        )
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Share of purchases with a coupon (raw, unadjusted)")
        _title(
            ax,
            theme,
            "Coupon use differs by region more than by income",
            "Raw coupon rates; purchases are not independent, so read differences loosely",
        )
        return _save(fig, out_dir, "explore_coupon_rate", theme)


def flavor_effects_chart(infer: Results, out_dir: Path, theme: Theme = LIGHT) -> Path:
    b = infer.tables["model_b"]
    flavors = b[b["label"].str.startswith("flavor: ") & b["discovery"]].sort_values("estimate")
    labels = [t.removeprefix("flavor: ") for t in flavors["label"]]
    est, low, high = (flavors[c].tolist() for c in ("estimate", "low", "high"))  # cents
    with _figure(theme, width=8.0, height=6.4) as (fig, ax):
        _zero(ax, theme)
        _dot_whisker(ax, theme, labels, est, low, high, [theme.blue] * len(labels), "{:+.0f}")
        ax.set_xlim(*_span(low + high, 0.0, right=0.15))
        ax.set_xlabel("Cents per pint vs vanilla (VAN); 95% interval clustered by household")
        _title(
            ax,
            theme,
            f"{len(labels)} flavors are priced differently from vanilla",
            "Flavor discoveries in the corrected model, other things equal",
        )
        return _save(fig, out_dir, "explore_flavor_effects", theme)


def residuals_chart(infer: Results, out_dir: Path, theme: Theme = LIGHT) -> Path:
    d = infer.tables["diagnostics"]
    with _figure(theme, height=4.0) as (fig, ax):
        ax.hexbin(
            d["fitted"],
            d["residual"],
            gridsize=60,
            bins="log",
            cmap="Blues",
            mincnt=1,
            linewidths=0,
        )
        ax.axhline(0, color=theme.text_secondary, linewidth=1)
        ax.set_xlabel("Fitted price per pint, dollars")
        ax.set_ylabel("Residual, dollars")
        ax.grid(color=theme.grid, linewidth=0.8)
        _title(
            ax,
            theme,
            "Residuals are centered but long-tailed",
            "Corrected model; darker = more purchases (log scale); hence clustered, robust errors",
        )
        return _save(fig, out_dir, "explore_residuals", theme)


def importance_chart(train: Results, out_dir: Path, theme: Theme = LIGHT, top: int = 8) -> Path:
    imp = train.tables["importance"].head(top)
    labels = imp["feature"].tolist()
    est = imp["auc_drop"].tolist()
    low = (imp["auc_drop"] - imp["fold_sd"]).tolist()
    high = (imp["auc_drop"] + imp["fold_sd"]).tolist()
    with _figure(theme, height=3.8) as (fig, ax):
        _zero(ax, theme)
        _dot_whisker(ax, theme, labels, est, low, high, [theme.orange] * len(labels), "{:.3f}")
        ax.set_xlim(*_span(low + high, 0.0))
        ax.set_xlabel("AUC drop when the feature is shuffled; whisker = ±1 SD over folds")
        _title(
            ax,
            theme,
            "One feature carries the model: the household's past coupon rate",
            "Permutation importance, preferred model, held-out purchases",
        )
        return _save(fig, out_dir, "explore_importance", theme)

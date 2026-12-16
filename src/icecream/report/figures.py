"""Charts for the README and notebook, each drawn for light and dark GitHub themes.

Design rules (applied to every chart):
- Color follows what is being compared, the same way everywhere: blue for
  across-household or demographics-only results, orange for the household's
  own history or the within-household view, aqua for a third estimand; gray
  for references (2020 numbers, the base rate, "arithmetic alone"). The
  power chart is the exception: its three effect sizes take the palette in
  order, and each is labeled.
- The palette passes the color-vision checks in both themes. In light mode
  orange and aqua are below 3:1 contrast with the background, so every mark
  is labeled directly and every number is also in docs/results.md.
- One x- and one y-axis per panel, 2px lines, >= 8px markers, recessive grid,
  intervals drawn wherever the analysis has them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from ..store import Results


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    blue: str
    orange: str
    aqua: str
    reference: str


LIGHT = Theme(
    "light",
    "#ffffff",
    "#191919",
    "#666666",
    "#e7e7e7",
    "#c2c2c2",
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
)
DARK = Theme(
    "dark",
    "#191919",
    "#efefef",
    "#9c9c9c",
    "#303030",
    "#474747",
    "#338ced",
    "#e76624",
    "#00a888",
    "#7a7a7a",
)
THEMES = (LIGHT, DARK)
DPI = 200  # the notebook lowers this to keep its file small

MODEL_NAMES = {
    "base rate": "Base rate (no information)",
    "logistic, demographics": "Logistic, demographics",
    "boosting, demographics": "Boosting, demographics",
    "logistic, + history": "Logistic, + own history",
    "boosting, + history": "Boosting, + own history",
}


def model_color(theme: Theme, model: str) -> str:
    if model == "base rate":
        return theme.reference
    return theme.orange if "history" in model else theme.blue


def _f(value: Any) -> float:
    """A table cell as a float (pandas cells are typed loosely)."""
    return float(value)


def minus(text: str) -> str:
    """Typographic minus signs for chart text."""
    return text.replace("-", "\u2212")


@contextmanager
def _figure(theme: Theme, width: float = 8.0, height: float = 4.2) -> Iterator[tuple[Figure, Axes]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "text.parse_math": False,  # "$2.50 to $4.50" is money, not math
        }
    ):
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        try:
            yield fig, ax
        finally:
            plt.close(fig)


def _title(ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot."""
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(ax.figure.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        note = ax.annotate(
            text,
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )
        note.set_in_layout(False)


def _label(ax: Axes, theme: Theme, text: str, xy: tuple[float, float], **kw: Any) -> None:
    style: dict[str, Any] = {
        "xytext": (6, 0),
        "textcoords": "offset points",
        "va": "center",
        "fontsize": 9,
        "color": theme.text,
    }
    ax.annotate(minus(text), xy, **(style | kw))


def _dot_whisker(
    ax: Axes,
    theme: Theme,
    labels: list[str],
    est: list[float],
    low: list[float],
    high: list[float],
    colors: list[str],
    fmt: str,
) -> None:
    """Horizontal rows: a dot for the estimate, a whisker for its interval, value at right."""
    y = np.arange(len(labels))[::-1]
    for yi, m, lo, hi, c in zip(y, est, low, high, colors, strict=True):
        if not np.isnan(lo):
            ax.plot([lo, hi], [yi, yi], color=c, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(
            m,
            yi,
            "o",
            markersize=8,
            color=c,
            markeredgecolor=theme.surface,
            markeredgewidth=2,
            zorder=3,
        )
        _label(ax, theme, fmt.format(m), (m if np.isnan(hi) else hi, yi))
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.spines["left"].set_visible(False)


def _span(values: list[float], *include: float, right: float = 0.22) -> tuple[float, float]:
    """x-limits covering every value (and references), with room for value labels."""
    finite = [v for v in [*values, *include] if not np.isnan(v)]
    lo, hi = min(finite), max(finite)
    width = hi - lo
    return lo - 0.06 * width, hi + right * width


def _zero(ax: Axes, theme: Theme) -> None:
    ax.axvline(0, color=theme.baseline, linewidth=1, zorder=1)


def _save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / (f"{stem}.png" if theme.name == "light" else f"{stem}-dark.png")
    fig.savefig(path, dpi=DPI)
    return path


# --- the charts --------------------------------------------------------------


def concentration_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    curve = describe.tables["concentration"]
    summary = describe.tables["summary"].set_index("metric")
    top = _f(summary.loc["top10_share", "estimate"])
    never = _f(summary.loc["households_never", "estimate"])
    x = np.r_[0.0, curve["household_share"].to_numpy()]
    y = np.r_[0.0, curve["coupon_share"].to_numpy()]
    with _figure(theme, height=4.4) as (fig, ax):
        ax.plot([0, 1], [0, 1], color=theme.reference, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.plot(x, y, color=theme.blue, linewidth=2)
        ax.plot(
            0.1,
            top,
            "o",
            markersize=8,
            color=theme.blue,
            markeredgecolor=theme.surface,
            markeredgewidth=2,
        )
        _label(
            ax,
            theme,
            f"The top 10% of households make {top:.0%} of coupon purchases",
            (0.1, top),
            xytext=(10, -14),
            va="top",
        )
        _label(
            ax,
            theme,
            f"{never:.0%} of households never use one",
            (1 - never, 1.0),
            xytext=(8, -14),
            va="top",
            color=theme.text_secondary,
        )
        _label(
            ax,
            theme,
            "If every household used coupons equally",
            (0.62, 0.62),
            xytext=(8, -4),
            va="top",
            color=theme.text_secondary,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.04)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Households, heaviest coupon users first")
        ax.set_ylabel("Share of all coupon purchases")
        ax.grid(color=theme.grid, linewidth=0.8)
        _title(
            ax,
            theme,
            "A few households make most coupon purchases",
            "Cumulative share of coupon purchases, by household",
        )
        return _save(fig, out_dir, "concentration", theme)


def mechanical_chart(describe: Results, out_dir: Path, theme: Theme) -> Path:
    sims = describe.tables["mechanical_sims"]["slope"].to_numpy()
    facts: dict[str, Any] = describe.facts["mechanical"]
    observed = float(facts["observed_slope"])
    with _figure(theme, height=3.8) as (fig, ax):
        ax.hist(sims, bins=40, color=theme.reference, edgecolor=theme.surface, linewidth=0.6)
        top = ax.get_ylim()[1] * 1.08
        ax.axvline(observed, color=theme.blue, linewidth=2)
        _label(
            ax,
            theme,
            f"Observed slope {observed:.3f}",
            (observed, top * 0.9),
            ha="right",
            xytext=(-6, 0),
        )
        _label(
            ax,
            theme,
            f"Arithmetic alone, {len(sims):,} simulations",
            (float(np.quantile(sims, 0.5)), top * 0.97),
            ha="center",
            xytext=(0, 0),
            color=theme.text_secondary,
        )
        ax.set_xlim(*_span([*sims.tolist(), observed], right=0.05))
        ax.set_ylim(0, top * 1.05)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Slope of price per pint on coupon per pint, among coupon purchases")
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        _title(
            ax,
            theme,
            "Bigger coupons go with pricier pints, beyond the arithmetic",
            "Observed slope vs the slope if coupons were a random share of each price",
        )
        return _save(fig, out_dir, "mechanical", theme)


CLAIM_LABELS = {
    "Using a coupon lowers the price": "Coupon use (gap at a $0 coupon)",
    "A bigger coupon goes with a higher price": "Coupon value, per $1 per pint",
    "Bigger households pay less": "Household size, per person",
    "Higher income pays more": "Income, per $100k",
    "Households with a microwave pay less": "Has a microwave",
}


def claims_chart(infer: Results, out_dir: Path, theme: Theme) -> Path:
    claims = infer.tables["claims"]
    claims = claims[claims["claim"].isin(list(CLAIM_LABELS))]
    labels = [
        f"{CLAIM_LABELS[c]}: {v}"
        for c, v in zip(claims["claim"], claims["verdict"].str.split(";").str[0], strict=True)
    ]
    est, low, high = (claims[c].tolist() for c in ("estimate", "low", "high"))
    with _figure(theme, width=8.6, height=3.9) as (fig, ax):
        _zero(ax, theme)
        _dot_whisker(ax, theme, labels, est, low, high, [theme.blue] * len(labels), "{:+.1f}")
        ax.set_xlim(*_span(low + high, 0.0))
        ax.set_xlabel("Cents per pint, 95% interval clustered by household")
        _title(
            ax,
            theme,
            "The 2020 claims, re-tested",
            "Corrected model, errors clustered by household; each row has its own unit",
        )
        return _save(fig, out_dir, "claims", theme)


def discoveries_chart(infer: Results, out_dir: Path, theme: Theme) -> Path:
    f = infer.facts
    rows = [
        ("2020 report", f["report_2020_discoveries"], theme.reference),
        ("2020 model, reproduced", f["model_a_discoveries"], theme.reference),
        ("Corrected model, households ignored", f["model_b_discoveries_unclustered"], theme.blue),
        ("Corrected model, clustered by household", f["model_b_discoveries"], theme.blue),
    ]
    y = np.arange(len(rows))[::-1]
    with _figure(theme, height=3.2) as (fig, ax):
        for yi, (_, n, color) in zip(y, rows, strict=True):
            ax.barh(yi, n, height=0.56, color=color)
            _label(ax, theme, f"{n}", (n, yi))
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(0, max(int(str(r[1])) for r in rows) * 1.12)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        ax.set_xlabel("Terms that pass the false-discovery cutoff (q = 0.05)")
        _title(
            ax,
            theme,
            "Treating repeat purchases as independent inflates the discoveries",
            "Each household's purchases are correlated; clustering accounts for that",
        )
        return _save(fig, out_dir, "discoveries", theme)


def coupon_gap_chart(
    infer: Results, within: Results, robust: Results, out_dir: Path, theme: Theme
) -> Path:
    contrasts = infer.tables["coupon_contrasts"].set_index("at")
    gap = within.tables["compare"].set_index("outcome").loc["price_per_pint"]
    checks = robust.tables["checks"]
    near = checks[checks["check"] == "3 no near-free"].set_index("metric")["value"]
    mixed = robust.tables["mixed_model"].iloc[0]
    hh = within.facts["households"]
    c_mean = _f(contrasts.loc["mean", "coupon_per_pint"])
    c_median = _f(contrasts.loc["median", "coupon_per_pint"])
    rows = [
        (
            f"Across households, mean coupon (${c_mean:.2f}/pint)",
            contrasts.loc["mean"],
            theme.blue,
        ),
        (
            f"Across households, median coupon (${c_median:.2f}/pint)",
            contrasts.loc["median"],
            theme.blue,
        ),
        (
            "Across households, near-free coupons removed",
            pd.Series(
                {
                    "estimate": float(near["contrast_at_mean"]),
                    "low": float(near["contrast_at_mean_low"]),
                    "high": float(near["contrast_at_mean_high"]),
                }
            ),
            theme.blue,
        ),
        (f"Same household, any coupon ({hh} households)", gap, theme.orange),
        (
            "Random-intercept model, mean coupon",
            pd.Series(
                {
                    "estimate": float(mixed["contrast_at_mean"]),
                    "low": float(mixed["contrast_at_mean_low"]),
                    "high": float(mixed["contrast_at_mean_high"]),
                }
            ),
            theme.aqua,
        ),
    ]
    est = [_f(r[1]["estimate"]) for r in rows]
    low = [_f(r[1]["low"]) for r in rows]
    high = [_f(r[1]["high"]) for r in rows]
    with _figure(theme, width=8.6, height=3.9) as (fig, ax):
        _zero(ax, theme)
        _dot_whisker(
            ax, theme, [r[0] for r in rows], est, low, high, [r[2] for r in rows], "{:+.1f}"
        )
        ax.set_xlim(*_span(low + high, 0.0))
        ax.set_xlabel("Cents per pint, before the coupon; 95% interval")
        _title(
            ax,
            theme,
            "Coupon purchases cost about the same per pint, or a few cents more",
            "A coupon purchase vs a purchase without one, price before the coupon",
        )
        return _save(fig, out_dir, "coupon_gap", theme)


def auc_chart(train: Results, out_dir: Path, theme: Theme) -> Path:
    s = train.tables["summary"].iloc[::-1].sort_values("auc", ascending=False, kind="stable")
    labels = [MODEL_NAMES.get(m, m) for m in s["model"]]
    colors = [model_color(theme, m) for m in s["model"]]
    low = [np.nan if m == "base rate" else v for m, v in zip(s["model"], s["auc_low"], strict=True)]
    high = [
        np.nan if m == "base rate" else v for m, v in zip(s["model"], s["auc_high"], strict=True)
    ]
    with _figure(theme, height=3.6) as (fig, ax):
        _dot_whisker(ax, theme, labels, s["auc"].tolist(), low, high, colors, "{:.3f}")
        ax.axvline(0.5, color=theme.baseline, linewidth=1, zorder=1)
        ax.set_xlim(0.45, 0.86)
        ax.set_xlabel("AUC on held-out households' target-half trips; corrected 95% interval")
        _title(
            ax,
            theme,
            "A household's own coupon history predicts far better than demographics",
            "Will this purchase use a coupon? 5 \u00d7 5 cross-validation grouped by household",
        )
        return _save(fig, out_dir, "auc", theme)


def subgroups_chart(train: Results, out_dir: Path, theme: Theme, folds_k: int) -> Path:
    from ..targeting import corrected_interval

    preferred = str(train.facts["preferred"])
    f = train.tables["folds"]
    f = f[f["model"] == preferred]
    metrics = [
        ("auc", "All held-out purchases"),
        ("auc_with_history", "Households with a history half"),
        ("auc_empty_history", "Households with no history (one trip)"),
        ("auc_household_weighted", "Each household weighted equally"),
    ]
    est, low, high = [], [], []
    for column, _ in metrics:
        values = f[column].dropna().to_numpy()
        lo, hi = corrected_interval(values, folds_k)
        est.append(float(values.mean()))
        low.append(lo)
        high.append(hi)
    colors = [theme.orange, theme.orange, theme.blue, theme.orange]
    with _figure(theme, height=3.4) as (fig, ax):
        _dot_whisker(ax, theme, [m[1] for m in metrics], est, low, high, colors, "{:.3f}")
        ax.axvline(0.5, color=theme.baseline, linewidth=1, zorder=1)
        ax.set_xlim(0.45, 0.88)
        ax.set_xlabel("AUC of the preferred model; corrected 95% interval")
        _title(
            ax,
            theme,
            "The model is only as good as the household's history",
            f"{MODEL_NAMES.get(preferred, preferred)}: AUC within groups of held-out purchases",
        )
        return _save(fig, out_dir, "auc_subgroups", theme)


def _gains(pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Share of purchases targeted (highest score first) vs share of coupon purchases found.

    Ties are broken at random with a fixed seed, so a constant score gives the diagonal.
    """
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(pred)), -pred["score"].to_numpy()))
    y = pred["y"].to_numpy()[order]
    found = np.r_[0.0, np.cumsum(y) / y.sum()]
    targeted = np.linspace(0, 1, len(found))
    return targeted, found


def gains_chart(train: Results, out_dir: Path, theme: Theme) -> Path:
    pred = train.tables["predictions"]
    pred = pred[pred["repeat"] == 0]
    shown = ["logistic, + history", "logistic, demographics"]
    with _figure(theme, height=4.4) as (fig, ax):
        ax.plot([0, 1], [0, 1], color=theme.reference, linewidth=1.5, linestyle=(0, (4, 3)))
        _label(
            ax,
            theme,
            "Random targeting",
            (0.7, 0.7),
            xytext=(8, -4),
            va="top",
            color=theme.text_secondary,
        )
        for model in shown:
            x, y = _gains(pred[pred["model"] == model])
            color = model_color(theme, model)
            ax.plot(x, y, color=color, linewidth=2, label=MODEL_NAMES[model])
            at = round(0.1 * (len(x) - 1))
            ax.plot(
                x[at],
                y[at],
                "o",
                markersize=8,
                color=color,
                markeredgecolor=theme.surface,
                markeredgewidth=2,
            )
            _label(
                ax,
                theme,
                f"Top 10% finds {y[at]:.0%}",
                (x[at], y[at]),
                # history curve: label to the right; demographics: below the diagonal
                **(
                    {"xytext": (10, 0)} if "history" in model else {"xytext": (10, -6), "va": "top"}
                ),
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Purchases targeted, highest score first")
        ax.set_ylabel("Coupon purchases found")
        ax.grid(color=theme.grid, linewidth=0.8)
        ax.legend(loc="lower right", frameon=False, labelcolor=theme.text)
        _title(
            ax,
            theme,
            "Targeting by history finds coupon users four times faster than chance",
            "Cumulative gains on held-out purchases (repeat 1 of the cross-validation)",
        )
        return _save(fig, out_dir, "gains", theme)


def calibration_chart(train: Results, out_dir: Path, theme: Theme) -> Path:
    cal = train.tables["calibration"]
    shown = ["logistic, + history", "logistic, demographics"]
    top = float(cal[cal["model"].isin(shown)][["predicted", "observed"]].max().max()) * 1.08
    with _figure(theme, width=6.8, height=4.8) as (fig, ax):
        ax.plot([0, top], [0, top], color=theme.reference, linewidth=1.5, linestyle=(0, (4, 3)))
        for model in shown:
            m = cal[cal["model"] == model]
            color = model_color(theme, model)
            ax.plot(
                m["predicted"],
                m["observed"],
                "o",
                color=color,
                linewidth=2,
                markersize=8,
                markeredgecolor=theme.surface,
                markeredgewidth=2,
                label=MODEL_NAMES[model],
            )
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Predicted coupon rate (decile of scores)")
        ax.set_ylabel("Observed coupon rate")
        ax.grid(color=theme.grid, linewidth=0.8)
        ax.legend(loc="upper left", frameon=False, labelcolor=theme.text)
        _title(
            ax,
            theme,
            "Predicted rates match what happened",
            "Calibration: one dot per score decile, held-out purchases; dashed line = perfect",
        )
        return _save(fig, out_dir, "calibration", theme)


def power_chart(design: Results, out_dir: Path, theme: Theme) -> Path:
    curve = design.tables["power_curve"]
    sizes = design.tables["sizes"].set_index("effect")
    colors = [theme.blue, theme.orange, theme.aqua]
    with _figure(theme, height=4.4) as (fig, ax):
        ax.axhline(0.8, color=theme.baseline, linewidth=1, linestyle=(0, (4, 3)))
        _label(
            ax,
            theme,
            "80% power",
            (curve["n_per_arm"].min(), 0.8),
            xytext=(2, 6),
            va="bottom",
            color=theme.text_secondary,
        )
        for effect, color in zip(sorted(curve["effect"].unique()), colors, strict=False):
            c = curve[curve["effect"] == effect]
            name = f"${effect:.2f} per household"
            ax.plot(c["n_per_arm"], c["power"], color=color, linewidth=2, label=name)
            n = int(sizes.loc[effect, "n_per_arm_final"])
            p = float(sizes.loc[effect, "power_final"])
            ax.plot(
                n,
                p,
                "o",
                markersize=8,
                color=color,
                markeredgecolor=theme.surface,
                markeredgewidth=2,
            )
            _label(ax, theme, f"{n:,}", (n, p), xytext=(8, -10), va="top")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Households per arm (log scale)")
        ax.set_ylabel("Power (two-sided test, 5% level)")
        ax.grid(color=theme.grid, linewidth=0.8)
        ax.legend(loc="lower right", frameon=False, labelcolor=theme.text)
        _title(
            ax,
            theme,
            "Detecting a small change in revenue needs thousands of households",
            "Stratified test of net revenue per household; dots: simulated power at the chosen n",
        )
        return _save(fig, out_dir, "power", theme)


def draw_all(results: dict[str, Results], out_dir: Path, folds: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme in THEMES:
        paths += [
            concentration_chart(results["describe"], out_dir, theme),
            mechanical_chart(results["describe"], out_dir, theme),
            claims_chart(results["infer"], out_dir, theme),
            discoveries_chart(results["infer"], out_dir, theme),
            coupon_gap_chart(
                results["infer"], results["within"], results["robust"], out_dir, theme
            ),
            auc_chart(results["train"], out_dir, theme),
            subgroups_chart(results["train"], out_dir, theme, folds),
            gains_chart(results["train"], out_dir, theme),
            calibration_chart(results["train"], out_dir, theme),
            power_chart(results["design"], out_dir, theme),
        ]
    return paths

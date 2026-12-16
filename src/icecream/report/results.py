"""docs/results.md and docs/model_card.md, generated from the saved results.

Every number the README and the notebook quote is in one of these files.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..config import Config
from ..store import Results
from .figures import MODEL_NAMES

Formats = dict[str, Callable[[Any], str]]


def table(df: pd.DataFrame, formats: Formats | None = None) -> str:
    """A GitHub markdown table; floats to 3 decimals unless a column has its own format."""
    formats = formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, row, strict=True):
            if c in formats:
                cells.append(formats[c](v))
            elif isinstance(v, float | np.floating):
                cells.append("" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def interval(est: float, low: float, high: float, fmt: str = "{:.3f}") -> str:
    """'est [low, high]'. One-decimal formats get a second decimal near zero, so a
    value like -0.006 doesn't print as '-0.0'."""
    if pd.isna(est):
        return ""
    near_zero = [v for v in (est, low, high) if not pd.isna(v) and 0 < abs(v) < 0.05]
    if ".1f}" in fmt and near_zero:
        fmt = fmt.replace(".1f}", ".2f}")
    if pd.isna(low):
        return fmt.format(est)
    return f"{fmt.format(est)} [{fmt.format(low)}, {fmt.format(high)}]"


def p_value(v: float) -> str:
    return "" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def _value(unit: str, v: float) -> str:
    if unit == "share":
        return f"{v:.1%}"
    if unit == "dollars":
        return f"${v:.2f}"
    return f"{v:.3f}"


def data_section(df: pd.DataFrame) -> str:
    """The data profile, from the checksum-verified file (prepared, not saved results)."""
    from .. import robustness, schema

    trips = df.groupby("household_id")["trip_id"].nunique()
    users = df[df["usecoup"].to_numpy(dtype=bool)]
    near = int(users["near_free"].sum())
    exact = int((users["couponper1"] >= users["priceper1"]).sum())
    profile = pd.DataFrame(
        {
            "": [
                "Purchases (rows)",
                "Households",
                "Flavors",
                "Pints",
                "Rows that exactly copy another row",
                "Shopping trips (groups of identical rows)",
                "Households seen on a single trip",
                "Rows with a $0 price",
                "Rows missing cable TV",
                "Coupon purchases",
                "Coupon worth >= 95% of the price (near-free)",
                "Coupon equal to the price",
            ],
            "Value": [
                f"{len(df):,}",
                f"{df['household_id'].nunique():,}",
                f"{df['flavor_descr'].nunique()}",
                f"{(df['oz'] == 16).mean():.1%}",
                f"{int(df[list(schema.COLUMNS)].duplicated().sum()):,}",
                f"{df['trip_id'].nunique():,}",
                f"{(trips == 1).mean():.1%} ({int((trips == 1).sum()):,})",
                f"{int((df['priceper1'] == 0).sum())}",
                f"{int(df['tvcable'].isna().sum())}",
                f"{len(users):,}",
                f"{near:,} ({near / len(users):.1%})",
                f"{exact:,} ({exact / len(users):.1%})",
            ],
        }
    )
    sizes = []
    for name, (_, change, *_) in robustness.CHECKS.items():
        changed = change(df)
        sizes.append(
            {
                "Check": name,
                "Rows": f"{len(changed):,}",
                "Share of rows kept": f"{len(changed) / len(df):.1%}",
                "Households": f"{changed['household_id'].nunique():,}",
            }
        )
    return "\n\n".join(
        [
            "## Data",
            table(profile),
            "### Rows used by each robustness check",
            table(pd.DataFrame(sizes)),
        ]
    )


def coupons_section(describe: Results) -> str:
    s = describe.tables["summary"]
    rows = pd.DataFrame(
        {
            "Measure": s["label"],
            "Estimate [95% household bootstrap interval]": [
                f"{_value(u, e)} [{_value(u, lo)}, {_value(u, hi)}]"
                for u, e, lo, hi in zip(s["unit"], s["estimate"], s["low"], s["high"], strict=True)
            ],
        }
    )
    m: dict[str, Any] = describe.facts["mechanical"]
    return "\n\n".join(
        [
            "## Q1. What coupons cost",
            table(rows),
            "**Is the price-coupon link just arithmetic?** Slope of price per pint on coupon "
            f"per pint among {m['coupon_purchases']:,} coupon purchases: observed "
            f"**{m['observed_slope']:.3f}**; if each coupon were a random share of its own "
            f"price, the slope would be {m['simulated_low']:.3f} to {m['simulated_high']:.3f} "
            f"(median {m['simulated_median']:.3f}). Verdict: **{m['verdict']}**.",
        ]
    )


def claims_section(infer: Results) -> str:
    f = infer.facts
    claims = infer.tables["claims"]
    rows = pd.DataFrame(
        {
            "2020 claim": claims["claim"],
            "Estimate [95% interval]": [
                interval(e, lo, hi, "{:+.1f}")
                for e, lo, hi in zip(claims["estimate"], claims["low"], claims["high"], strict=True)
            ],
            "Unit": claims["unit"],
            "p": claims["p"].map(p_value),
            "Verdict": claims["verdict"],
            "Detail": claims["detail"],
        }
    )
    c = infer.tables["coupon_contrasts"]
    contrasts = pd.DataFrame(
        {
            "Coupon size": [
                f"{a} (${v:.2f} per pint)"
                for a, v in zip(c["at"], c["coupon_per_pint"], strict=True)
            ],
            "Coupon purchase vs none, cents per pint": [
                interval(e, lo, hi, "{:+.1f}")
                for e, lo, hi in zip(c["estimate"], c["low"], c["high"], strict=True)
            ],
            "p": c["p"].map(p_value),
        }
    )
    models = pd.DataFrame(
        {
            "": [
                "Rows",
                "Terms",
                "Benjamini-Hochberg cutoff (q = 0.05)",
                "Discoveries",
                "Discoveries if households are ignored",
                "R² (in sample)",
                "R² (household-grouped CV)",
            ],
            "2020 model, reproduced (Model A)": [
                f"{f['model_a_rows']:,}",
                str(f["model_a_terms"]),
                f"{f['model_a_cutoff']:.4f} (2020 report: {f['report_2020_cutoff']})",
                f"{f['model_a_discoveries']} (2020 report: {f['report_2020_discoveries']})",
                f"{f['model_a_discoveries']}",
                "",
                "",
            ],
            "Corrected model (Model B)": [
                f"{f['model_b_rows']:,} ({f['model_b_households']:,} households)",
                str(f["model_b_terms"]),
                f"{f['model_b_cutoff']:.4f}",
                str(f["model_b_discoveries"]),
                str(f["model_b_discoveries_unclustered"]),
                f"{f['model_b_r2']:.3f}",
                f"{f['model_b_cv_r2']:.3f}",
            ],
        }
    )
    return "\n\n".join(
        [
            "## Q2. The 2020 claims, re-tested",
            "Model A is the 2020 regression (log price, linear income, ordinary errors). "
            "Model B is the corrected one: price per pint in cents, income in bands, coupon "
            "value per pint, errors clustered by household. Median price per pint: "
            f"${f['median_price_per_pint']:.2f}.",
            table(models),
            table(rows),
            "**The coupon-use contrast.** Coupon value is 0 whenever no coupon is used, so "
            "the coupon-use coefficient alone is the gap at a $0 coupon. The meaningful "
            "comparison adds the coupon-value slope at a real coupon size:",
            table(contrasts),
        ]
    )


def coefficient_table(infer: Results, model: str, fmt: str) -> str:
    t = infer.tables[model]
    return table(
        pd.DataFrame(
            {
                "Term": t["label"],
                "Estimate [95% interval]": [
                    interval(e, lo, hi, fmt)
                    for e, lo, hi in zip(t["estimate"], t["low"], t["high"], strict=True)
                ],
                "p": t["p"].map(p_value),
                "Discovery": t["discovery"].map({True: "yes", False: ""}),
            }
        )
    )


def targeting_section(train: Results, cfg: Config) -> str:
    s = train.tables["summary"]
    rows = pd.DataFrame(
        {
            "Model": [MODEL_NAMES.get(m, m) for m in s["model"]],
            "AUC [corrected 95% interval]": [
                interval(a, lo, hi)
                for a, lo, hi in zip(s["auc"], s["auc_low"], s["auc_high"], strict=True)
            ],
            "AUC, households weighted equally": s["auc_household_weighted"],
            "AUC, with history": s["auc_with_history"],
            "AUC, no history": s["auc_empty_history"],
            "AUC, household level": s["auc_household_level"],
            "Average precision": s["average_precision"],
            "Brier": s["brier"],
            "Lift, top 10%": s["lift_10"],
            "Lift, top 20%": s["lift_20"],
        }
    )
    d = train.tables["differences"]
    diffs = pd.DataFrame(
        {
            "Model": [MODEL_NAMES.get(m, m) for m in d["model"]],
            "vs": [MODEL_NAMES.get(m, m) for m in d["versus"]],
            "AUC difference [corrected 95% interval]": [
                interval(e, lo, hi, "{:+.3f}")
                for e, lo, hi in zip(d["difference"], d["low"], d["high"], strict=True)
            ],
        }
    )
    imp = train.tables["importance"]
    cal = train.tables["calibration"]
    cal = cal.assign(model=cal["model"].map(lambda m: MODEL_NAMES.get(m, m)))
    f = train.facts
    preferred = str(f["preferred"])
    a = cfg.analysis
    return "\n\n".join(
        [
            "## Q3. Who will use a coupon?",
            f"{a.repeats} \u00d7 {a.folds}-fold cross-validation grouped by household; within "
            "each held-out household, its trips are split at random into a history half and a "
            "target half (there are no dates), and the target half is scored from the history. "
            "Coupon rate among target purchases: "
            f"{f['coupon_rate_target']:.1%}; {f['target_rows_per_repeat']:,} target purchases "
            f"per repeat. Preferred model: **{MODEL_NAMES.get(preferred, preferred)}**"
            f" ({'shipped' if f['shipped'] else 'not shipped'}).",
            table(rows),
            "### Differences between models",
            table(diffs),
            "### Permutation importance (preferred model)",
            table(
                imp.rename(
                    columns={
                        "feature": "Feature",
                        "auc_drop": "AUC drop",
                        "fold_sd": "SD over folds",
                    }
                ),
                {"AUC drop": "{:.4f}".format, "SD over folds": "{:.4f}".format},
            ),
            "### Targeting the top-scored purchases (repeat 1, pooled over folds)",
            "Each row ranks all held-out purchases of repeat 1 by score; the gains chart "
            "draws the same curves. (The lift in the first table is a mean over folds.)",
            table(
                pd.concat(
                    [
                        threshold_table(train, model).assign(Model=MODEL_NAMES.get(model, model))
                        for model in (preferred, "logistic, demographics")
                    ]
                )[["Model", *threshold_table(train, preferred).columns]]
            ),
            "### Calibration by score decile (repeat 1): predicted / observed coupon rate",
            table(calibration_wide(cal)),
        ]
    )


def calibration_wide(cal: pd.DataFrame) -> pd.DataFrame:
    """One row per score decile, one column per model: 'predicted / observed'."""
    cells = cal.assign(
        decile=cal.groupby("model", sort=False).cumcount() + 1,
        cell=[f"{p:.3f} / {o:.3f}" for p, o in zip(cal["predicted"], cal["observed"], strict=True)],
    )
    columns: dict[str, list[str]] = {"Decile": [str(d) for d in sorted(cells["decile"].unique())]}
    for model, group in cells.groupby("model", sort=False):
        columns[str(model)] = group.sort_values("decile")["cell"].tolist()
    return pd.DataFrame(columns)


def within_section(within: Results) -> str:
    w = within.tables["compare"]
    f = within.facts
    rows = pd.DataFrame(
        {
            "Outcome": w["label"],
            "Coupon purchase vs none, same household [95% interval]": [
                interval(e, lo, hi, "{:+.2f}") + f" {u}"
                for e, lo, hi, u in zip(w["estimate"], w["low"], w["high"], w["unit"], strict=True)
            ],
            "p": w["p"].map(p_value),
            "Raw mean without a coupon (scale only)": [
                f"{v:.1f} cents" if o == "price_per_pint" else f"{v:.2f}%"
                for o, v in zip(w["outcome"], w["raw_mean_without_coupon"], strict=True)
            ],
        }
    )
    return "\n\n".join(
        [
            "## Q4. Same household, with and without a coupon",
            f"{f['households']:,} households made purchases both with and without a coupon "
            f"({f['purchases']:,} purchases, {f['coupon_purchases']:,} with a coupon). Household "
            "fixed effects, errors clustered by household.",
            table(rows),
        ]
    )


def design_section(design: Results) -> str:
    s = design.tables["sizes"]
    f = design.facts
    sizes = pd.DataFrame(
        {
            "Effect on net revenue per household": [f"${e:.2f}" for e in s["effect"]],
            "Share of the mean": s["effect_share_of_mean"].map("{:.1%}".format),
            "Households per arm": s["n_per_arm_final"].map("{:,}".format),
            "Without stratifying": s["n_per_arm_unstratified"].map("{:,}".format),
            "Simulated power": s["power_final"].map("{:.3f}".format),
            "Searched by simulation": s["searched"].map({True: "yes", False: "no"}),
        }
    )
    st = design.tables["strata"]
    strata = pd.DataFrame(
        {
            "Stratum (pre-period coupon use)": st["stratum"],
            "Households": st["households"].map("{:,}".format),
            "Mean net revenue": st["mean_net_revenue"].map("${:.2f}".format),
            "SD": st["sd_net_revenue"].map("${:.2f}".format),
            "Coupon dollars per household": st["coupon_dollars"].map("${:.2f}".format),
            "Share of purchases with a coupon": st["coupon_purchase_share"].map("{:.1%}".format),
            "Window purchases": st["window_purchases"].map("{:,}".format),
        }
    )
    return "\n\n".join(
        [
            "## Q5. The experiment to run",
            f"Outcome: net revenue per household (price after coupons) in the window half of "
            f"its trips; mean **${f['mean_net_revenue']:.2f}**, SD ${f['sd_overall']:.2f} overall "
            f"and ${f['sd_within_strata']:.2f} within strata; {f['households']:,} households. "
            f"Coupon dollars per household: ${f['coupon_dollars_per_household']:.2f}; share of "
            f"window purchases with a coupon: {f['coupon_purchase_share']:.1%}. "
            f'{f["never_with_empty_pre"]:,} "never" households have no pre-period purchase.',
            table(sizes),
            table(strata),
        ]
    )


CHECK_METRICS = {
    "coupon_rate": "Purchases with a coupon",
    "near_free": "Near-free coupon purchases",
    "top10_share": "Top 10% households' share",
    "mechanical": "Price-coupon link",
    "observed_slope": "Observed slope",
    "model_b_discoveries": "Model B discoveries",
    "contrast_at_mean": "Coupon purchase contrast at the mean coupon",
    "auc": "Preferred model AUC",
    "auc_drop": "AUC drop vs main",
}


def _number(v: object) -> Any:
    """Robustness values are stored as text; numbers come back as floats."""
    try:
        return float(str(v))
    except ValueError:
        return v


def _change_label(change: str) -> str:
    """'3 no near-free: claim: X' -> 'check 3 (no near-free): X'."""
    check, _, metric = change.partition(": ")
    number, _, name = check.partition(" ")
    what = CHECK_METRICS.get(metric, metric.removeprefix("claim: "))
    return f"check {number} ({name}): {what}"


def robustness_section(robust: Results) -> str:
    c = robust.tables["checks"]
    wide: dict[str, dict[str, str]] = {}
    lookup = {
        (k, m): _number(v) for k, m, v in zip(c["check"], c["metric"], c["value"], strict=True)
    }
    units = {(k, m): u for k, m, u in zip(c["check"], c["metric"], c["unit"], strict=True)}
    changed = {
        (k, m)
        for k, m, s in zip(c["check"], c["metric"], c["same_conclusion"], strict=True)
        if s is False
    }
    checks = list(dict.fromkeys(c["check"]))
    metrics = list(dict.fromkeys(c["metric"]))
    for metric in metrics:
        if metric.endswith(("_low", "_high")):
            continue
        name = CHECK_METRICS.get(metric, metric.removeprefix("claim: "))
        wide[name] = {}
        for check in checks:
            v = lookup.get((check, metric))
            if v is None:
                text = ""
            elif metric == "contrast_at_mean":
                text = interval(
                    float(v),
                    float(lookup.get((check, "contrast_at_mean_low"), np.nan)),
                    float(lookup.get((check, "contrast_at_mean_high"), np.nan)),
                    "{:+.1f}",
                )
                if units.get((check, metric)):
                    text += f" ({units[(check, metric)].replace(' x100', ' \u00d7100')})"
            elif metric == "auc":
                text = interval(float(v), float(lookup.get((check, "auc_low"), np.nan)), np.nan)
                low = lookup.get((check, "auc_low"))
                text = f"{float(v):.3f} (low {float(low):.3f})" if low is not None else text
            elif metric in {"coupon_rate", "near_free", "top10_share"}:
                text = f"{float(v):.1%}"
            elif metric == "model_b_discoveries":
                text = f"{float(v):.0f}"
            elif metric == "auc_drop":
                text = f"{float(v):+.3f}"
            elif isinstance(v, str):
                text = v
            else:
                text = f"{float(v):.3f}"
            if (check, metric) in changed:
                text = f"**{text}** ⚠"
            wide[name][check] = text
    wide.pop("auc_low", None)
    frame = pd.DataFrame(wide).T.reset_index(names="Result")
    desc = dict(zip(c["check"], c["description"], strict=True))
    legend = pd.DataFrame({"Check": checks, "What changes": [desc[k] for k in checks]})
    mixed = robust.tables["mixed_model"]
    m0 = mixed.iloc[0]
    mixed_rows = pd.DataFrame(
        {
            "Term": mixed["term"],
            "Estimate [95% interval], cents per pint": [
                interval(e, lo, hi, "{:+.1f}")
                for e, lo, hi in zip(mixed["estimate"], mixed["low"], mixed["high"], strict=True)
            ],
        }
    )
    changes: list[str] = robust.facts["changed"]
    return "\n\n".join(
        [
            "## Robustness",
            table(legend),
            "Each column re-runs the headline numbers on changed data. ⚠ marks a "
            "conclusion that changes. Check 6 is illustrative: subtracting the coupon from "
            "the price moves the coupon-value coefficient by exactly 100 cents by construction, "
            "so it never counts as a change.",
            table(frame),
            "Conclusions that change: "
            + ("; ".join(_change_label(c) for c in changes) or "none")
            + ".",
            "### Check 4: random-intercept (mixed) model",
            f"Converged: {'yes' if bool(m0['converged']) else 'no'}. Household variance "
            f"{m0['household_variance']:.3f}, "
            f"residual variance {m0['residual_variance']:.3f} (dollars²). Coupon purchase "
            f"contrast at ${m0['contrast_coupon_per_pint']:.2f} per pint: "
            + interval(
                float(m0["contrast_at_mean"]),
                float(m0["contrast_at_mean_low"]),
                float(m0["contrast_at_mean_high"]),
                "{:+.1f}",
            )
            + " cents per pint. A random intercept mixes within- and between-household "
            "variation, so this is a different estimand from Model B.",
            table(mixed_rows),
        ]
    )


def threshold_table(
    train: Results, model: str | None = None, shares: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
) -> pd.DataFrame:
    """Targeting the top share of purchases by score: what it finds (repeat 1, pooled folds).

    model defaults to the preferred one. Ties are broken at random with a fixed seed.
    """
    model = model or str(train.facts["preferred"])
    pred = train.tables["predictions"]
    pred = pred[(pred["repeat"] == 0) & (pred["model"] == model)]
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(pred)), -pred["score"].to_numpy()))
    y = pred["y"].to_numpy()[order]
    scores = pred["score"].to_numpy()[order]
    rows = []
    for share in shares:
        k = round(share * len(y))
        rows.append(
            {
                "Target the top": f"{share:.0%}",
                "Score cutoff": f"{scores[k - 1]:.3f}",
                "Coupon rate in the group": f"{y[:k].mean():.1%}",
                "Share of coupon purchases found": f"{y[:k].sum() / y.sum():.1%}",
                "Lift": f"{y[:k].mean() / y.mean():.2f}",
            }
        )
    return pd.DataFrame(rows)


def results_markdown(results: dict[str, Results], cfg: Config, df: pd.DataFrame) -> str:
    fingerprints = {r.fingerprint for r in results.values()}
    return (
        "\n\n".join(
            [
                "# Results",
                "Generated by `uv run icecream report` from the saved results; do not edit by "
                "hand. Every number in the README is here. Results fingerprint: "
                + ", ".join(sorted(f[:12] for f in fingerprints))
                + ".",
                data_section(df),
                coupons_section(results["describe"]),
                claims_section(results["infer"]),
                targeting_section(results["train"], cfg),
                within_section(results["within"]),
                design_section(results["design"]),
                robustness_section(results["robust"]),
                "## Appendix: coefficients",
                "### Model A (2020 model, reproduced; outcome log(1 + price))",
                coefficient_table(results["infer"], "model_a", "{:+.4g}"),
                "### Model B (corrected; cents per pint)",
                coefficient_table(results["infer"], "model_b", "{:+.2f}"),
            ]
        )
        + "\n"
    )


def model_card(card: dict[str, Any], cfg: Config) -> str:
    m = card["metrics"]
    h = card["history_sizes"]
    versions = card.get("versions", {})
    lines = [
        "# Model card: coupon propensity",
        "Generated by `uv run icecream report` from `data/models/coupon_propensity/card.json`; "
        "do not edit by hand.",
        "## What it does",
        f"Scores how likely a household's next Ben & Jerry's purchase is to use a coupon. "
        f"Model: **{MODEL_NAMES.get(card['preferred'], card['preferred'])}**: the simplest model "
        f"within {cfg.targeting.same_model_margin} AUC of the best; shipped because its "
        f"{card['reason']}. Saved with skops; loading checks every "
        "type against an allow-list.",
        "## Intended use",
        "Ranking households for a coupon test or mailing, together with the experiment in "
        "the README. Not for pricing individual households, and not as an estimate of what a "
        "coupon causes.",
        "## Validation",
        f"{card['validation']}. AUC **{m['auc']:.3f}** "
        f"[{m['auc_low']:.3f}, {m['auc_high']:.3f}]; households with a history half "
        f"{m['auc_with_history']:.3f}; households with none {m['auc_empty_history']:.3f}; "
        f"each household weighted equally {m['auc_household_weighted']:.3f}; one score per "
        f"household {m['auc_household_level']:.3f}; lift in the top "
        f"{cfg.targeting.lift_at[0]:.0%} {m['lift_10']:.2f}.",
        "## History sizes",
        f"Validated: a median of {h['validated_median']:.0f} history purchase(s), max "
        f"{h['validated_max']:.0f}, {h['validated_empty_share']:.0%} with none. Served "
        f"(scoring uses every purchase given): median {h['served_median']:.0f}, max "
        f"{h['served_max']:.0f}.",
        "## Limits",
        "\n".join(f"- {x}" for x in card["limits"]),
        "## Data",
        f"`ben-and-jerry-cleaned.csv`, sha256 `{card['data_sha256']}`.",
        "## Versions",
        "\n".join(f"- {k} {v}" for k, v in sorted(versions.items())) or "- not recorded",
        "## Configuration",
        "```json\n" + json.dumps(card["config"], indent=2, sort_keys=True) + "\n```",
    ]
    return "\n\n".join(lines) + "\n"

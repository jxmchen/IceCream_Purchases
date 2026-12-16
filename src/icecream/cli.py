"""Command line: `icecream <stage>`.

Each stage reads the typed config (configs/default.toml), so every run uses
the same settings unless a flag overrides them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import (
    config,
    coupons,
    data,
    experiment,
    features,
    inference,
    registry,
    robustness,
    schema,
    store,
    targeting,
    tracking,
    within,
)


def _cmd_fetch(cfg: config.Config, _: argparse.Namespace) -> int:
    path = data.fetch(cfg)
    print(f"data ready: {path}")
    return 0


def _cmd_validate(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("validate", cfg) as run:
        df = data.load(cfg)
        run.data_sha256 = cfg.data.sha256  # load() has just verified the file matches
        run.log(
            rows=len(df),
            households=int(df["household_id"].nunique()),
            warnings=schema.warnings(df),
        )
    print(
        f"contract passed: {len(df):,} purchases, {df['household_id'].nunique():,} households, "
        f"{df.shape[1]} columns"
    )
    for w in schema.warnings(df):
        print(f"  note: {w}")
    return 0


def _prepared(cfg: config.Config, run: tracking.Run) -> pd.DataFrame:
    df = features.prepare(data.load(cfg), near_free_share=cfg.analysis.near_free_share)
    run.data_sha256 = cfg.data.sha256  # load() verified it
    return df


def _cmd_describe(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("describe", cfg) as run:
        df = _prepared(cfg, run)
        summary = coupons.summarize(df, cfg)
        link, sims = coupons.mechanical_link(df, cfg)
        path = store.save(
            "describe",
            cfg,
            {
                "summary": summary,
                "concentration": coupons.concentration_curve(df),
                "mechanical_sims": pd.DataFrame({"slope": sims}),
            },
            {"mechanical": link},
        )
        run.output(path)
        run.log(**{str(r.metric): r.estimate for r in summary.itertuples()}, mechanical=link)
    for r in summary.itertuples():
        print(f"{r.label:<52} {r.estimate:8.3f}  [{r.low:.3f}, {r.high:.3f}]")
    print(
        f"price-coupon slope {link['observed_slope']:.3f}; arithmetic alone gives "
        f"{link['simulated_low']:.3f} to {link['simulated_high']:.3f}: {link['verdict']}"
    )
    return 0


def _cmd_infer(cfg: config.Config, _: argparse.Namespace) -> int:
    mechanical = store.load("describe", cfg).facts["mechanical"]["verdict"]
    with tracking.track("infer", cfg) as run:
        df = _prepared(cfg, run)
        q2 = inference.fit_models(df, cfg, mechanical)
        path = store.save(
            "infer",
            cfg,
            {
                "model_a": q2.model_a,
                "model_b": q2.model_b,
                "claims": q2.claims,
                "diagnostics": q2.diagnostics,
                "coupon_contrasts": q2.contrasts,
            },
            q2.facts,
        )
        run.output(path)
        run.log(**q2.facts)
    v = q2.facts
    print(
        f"2020 model re-run: cutoff {v['model_a_cutoff']:.5f}, {v['model_a_discoveries']} "
        f"discoveries (2020 report: {v['report_2020_cutoff']}, {v['report_2020_discoveries']})"
    )
    print(
        f"corrected model: {v['model_b_discoveries']} discoveries with household-clustered "
        f"errors ({v['model_b_discoveries_unclustered']} without)"
    )
    for r in q2.claims.itertuples():
        print(f"  {r.claim:<50} {r.verdict}")
    return 0


def _cmd_train(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("train", cfg) as run:
        df = _prepared(cfg, run)
        cv = targeting.cross_validate(df, cfg)
        summary = cv.summary.set_index("model")
        best: dict[str, float] = {
            str(k): float(v) for k, v in summary.loc[cv.preferred].to_dict().items()
        }
        diffs = pd.concat(
            [
                targeting.differences(cv.folds, cfg, "base rate"),
                targeting.differences(cv.folds, cfg, "logistic, demographics"),
            ],
            ignore_index=True,
        )
        calibration = pd.concat(
            [targeting.calibration(cv.predictions, name) for name, *_ in targeting.MODELS[1:]],
            ignore_index=True,
        )
        importance = targeting.importance(df, cfg, cv.preferred)
        facts = {
            "preferred": cv.preferred,
            "shipped": cv.ship,
            "target_rows_per_repeat": int(len(cv.predictions) / len(targeting.MODELS))
            // cfg.analysis.repeats,
            "coupon_rate_target": float(cv.predictions["y"].mean()),
        }
        card = {
            "model": registry.NAME,
            "preferred": cv.preferred,
            "shipped": cv.ship,
            "reason": (
                f"AUC interval lower end {best['auc_low']:.3f} is above "
                f"{cfg.targeting.ship_auc_floor}"
                if cv.ship
                else f"AUC interval lower end {best['auc_low']:.3f} is not above "
                f"{cfg.targeting.ship_auc_floor}"
            ),
            "metrics": best,
            "validation": (
                f"{cfg.analysis.repeats} x {cfg.analysis.folds}-fold cross-validation grouped by "
                "household, scored on each household's held-out (target) half of its trips"
            ),
            "data_sha256": cfg.data.sha256,
            "config": cfg.as_dict(),
            "history_sizes": targeting.history_sizes(df, cfg),
            "limits": [
                "Scores rest mostly on the household's own past coupon rate; a household with "
                "no purchase history gets about the demographics model's accuracy.",
                "There are no dates: validation split each household's trips at random, not "
                "past against future, so it is optimistic for real forward prediction.",
                "A trip is a set of identical rows; different flavors bought together with one "
                "coupon can fall on both sides of the split, which flatters the AUC.",
                "Scoring treats all given purchases as history, more than the about 40% of "
                "a household's purchases used as history in validation, so served scores are "
                "more extreme than validated.",
                "Ben & Jerry's buyers in one household panel only; associations, not effects "
                "of sending a coupon.",
            ],
        }
        final = targeting.fit_final(df, cfg, cv.preferred) if cv.ship else None
        run.output(registry.save(final, card))
        run.output(
            store.save(
                "train",
                cfg,
                {
                    "folds": cv.folds,
                    "summary": cv.summary,
                    "differences": diffs,
                    "calibration": calibration,
                    "importance": importance,
                    "predictions": cv.predictions[cv.predictions["repeat"] == 0],
                },
                facts,
            )
        )
        run.log(**facts, auc=best["auc"], auc_low=best["auc_low"])
    for r in cv.summary.itertuples():
        print(
            f"  {r.model:<24} AUC {r.auc:.3f} [{r.auc_low:.3f}, {r.auc_high:.3f}]"
            f"  lift@10% {r.lift_10:.2f}"
        )
    print(
        f"preferred: {cv.preferred}; {'shipped' if cv.ship else 'not shipped'} ({card['reason']})"
    )
    return 0


def _cmd_score(cfg: config.Config, args: argparse.Namespace) -> int:
    model = registry.load()
    purchases = features.prepare(
        data.parse(Path(args.input).read_bytes(), scoring=True),
        near_free_share=cfg.analysis.near_free_share,
    )
    scores = model.score_households(purchases)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    print(f"scored {len(scores):,} households -> {args.output}")
    return 0


def _cmd_within(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("within", cfg) as run:
        df = _prepared(cfg, run)
        table, facts = within.compare(df)
        run.output(store.save("within", cfg, {"compare": table}, facts))
        run.log(**facts)
    print(f"{facts['households']:,} households with both kinds of purchase:")
    for r in table.itertuples():
        print(f"  {r.label:<34} {r.estimate:+.2f} {r.unit} [{r.low:+.2f}, {r.high:+.2f}]")
    return 0


def _cmd_design(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("design", cfg) as run:
        df = _prepared(cfg, run)
        d = experiment.design(df, cfg)
        tables = {"sizes": d.sizes, "power_curve": d.power_curve, "strata": d.strata}
        run.output(store.save("design", cfg, tables, d.facts))
        run.log(**d.facts)
    for r in d.sizes.itertuples():
        print(
            f"  detect ${r.effect:.2f} per household ({r.effect_share_of_mean:.0%} of mean): "
            f"{r.n_per_arm_final:,} households per arm (simulated power {r.power_final:.2f})"
        )
    return 0


def _cmd_robust(cfg: config.Config, _: argparse.Namespace) -> int:
    preferred = store.load("train", cfg).facts["preferred"]
    with tracking.track("robust", cfg) as run:
        df = _prepared(cfg, run)
        table, mixed = robustness.run(df, cfg, str(preferred))
        changed = table[table["same_conclusion"].eq(False)]
        facts = {
            "preferred": preferred,
            "changed": [
                f"{c}: {m}" for c, m in zip(changed["check"], changed["metric"], strict=True)
            ],
        }
        table = table.assign(value=table["value"].astype(str), main=table["main"].astype(str))
        run.output(store.save("robust", cfg, {"checks": table, "mixed_model": mixed}, facts))
        run.log(**facts)
    print("conclusions that change under a check:")
    for line in facts["changed"] or ["  none"]:
        print(f"  {line}")
    return 0


REPORT_STAGES = ("describe", "infer", "train", "within", "design", "robust")


def _cmd_report(cfg: config.Config, _: argparse.Namespace) -> int:
    from .report import figures, results

    loaded = {stage: store.load(stage, cfg) for stage in REPORT_STAGES}
    # Only the default settings write the committed report; others go next to their results.
    committed = cfg.as_dict() == config.load().as_dict()
    out = config.DOCS_DIR if committed else config.DATA_DIR / "report"
    with tracking.track("report", cfg) as run:
        paths = figures.draw_all(loaded, out / "figures", cfg.analysis.folds)
        out.mkdir(parents=True, exist_ok=True)
        results_file = out / "results.md"
        df = _prepared(cfg, run)
        results_file.write_text(results.results_markdown(loaded, cfg, df), encoding="utf-8")
        card_file = out / "model_card.md"
        card = registry.load_card()
        if card["config"] != cfg.as_dict():
            raise config.ConfigError(
                "the saved model was trained with other settings: run `uv run icecream train` "
                "again with these settings"
            )
        card_file.write_text(results.model_card(card, cfg), encoding="utf-8")
        for path in [*paths, results_file, card_file]:
            run.output(path)
    print(f"{len(paths)} charts, results and model card written to {out}")
    return 0


PIPELINE = ("fetch", "validate", "describe", "infer", "train", "within", "design", "robust")


def _cmd_all(cfg: config.Config, args: argparse.Namespace) -> int:
    for name in [*PIPELINE, "report"]:
        print(f"== {name}")
        handler, _ = STAGES[name]
        if (code := handler(cfg, args)) != 0:
            return code
    return 0


STAGES = {
    "fetch": (_cmd_fetch, "download the data once and verify its checksum"),
    "validate": (_cmd_validate, "load the data and check it against the data contract"),
    "describe": (_cmd_describe, "Q1: what coupons cost, with household-bootstrap intervals"),
    "infer": (_cmd_infer, "Q2: the 2020 model reproduced, corrected, and its claims judged"),
    "train": (_cmd_train, "Q3: coupon-use models, validated by household; ship the preferred"),
    "score": (_cmd_score, "score households in a purchases CSV with the shipped model"),
    "within": (_cmd_within, "Q4: coupon vs non-coupon purchases within the same household"),
    "design": (_cmd_design, "Q5: sample sizes for a randomized coupon test, checked by simulation"),
    "robust": (_cmd_robust, "re-run the headline results under each robustness check"),
    "report": (_cmd_report, "charts, docs/results.md and docs/model_card.md from saved results"),
    "all": (_cmd_all, "every stage in order, from fetch to report"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icecream", description="Coupons and prices in Ben & Jerry's purchase data."
    )
    parser.add_argument(
        "--config", type=Path, default=config.CONFIG_FILE, help="settings file (TOML)"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="cross-validation repeats, overriding the config (e.g. 2 for a quick run)",
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, (_, help_text) in STAGES.items():
        p = sub.add_parser(name, help=help_text)
        if name == "score":
            p.add_argument("--input", required=True, help="purchases CSV in the data's format")
            p.add_argument("--output", required=True, help="where to write household scores")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler, _ = STAGES[args.stage]
    try:
        cfg = config.load(args.config)
        if args.repeats is not None:
            cfg = cfg.with_overrides(repeats=args.repeats)
        return handler(cfg, args)
    except (
        FileNotFoundError,
        config.ConfigError,
        data.DataIntegrityError,
        data.DownloadError,
        store.StaleResultsError,
        registry.UntrustedModelError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

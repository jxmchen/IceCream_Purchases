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

from . import config, coupons, data, features, inference, schema, store, tracking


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


STAGES = {
    "fetch": (_cmd_fetch, "download the data once and verify its checksum"),
    "validate": (_cmd_validate, "load the data and check it against the data contract"),
    "describe": (_cmd_describe, "Q1: what coupons cost, with household-bootstrap intervals"),
    "infer": (_cmd_infer, "Q2: the 2020 model reproduced, corrected, and its claims judged"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icecream", description="Coupons and prices in Ben & Jerry's purchase data."
    )
    parser.add_argument(
        "--config", type=Path, default=config.CONFIG_FILE, help="settings file (TOML)"
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, (_, help_text) in STAGES.items():
        sub.add_parser(name, help=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler, _ = STAGES[args.stage]
    try:
        cfg = config.load(args.config)
        return handler(cfg, args)
    except (
        FileNotFoundError,
        config.ConfigError,
        data.DataIntegrityError,
        data.DownloadError,
        store.StaleResultsError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

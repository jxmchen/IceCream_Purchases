"""Command line: `icecream <stage>`.

Each stage reads the typed config (configs/default.toml), so every run uses
the same settings unless a flag overrides them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import config, data, schema, tracking


def _cmd_fetch(cfg: config.Config, _: argparse.Namespace) -> int:
    path = data.fetch(cfg)
    print(f"data ready: {path.relative_to(config.PROJECT_ROOT)}")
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


STAGES = {
    "fetch": (_cmd_fetch, "download the data once and verify its checksum"),
    "validate": (_cmd_validate, "load the data and check it against the data contract"),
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
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

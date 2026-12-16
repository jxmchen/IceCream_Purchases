"""Saved results: tables (parquet) and facts (JSON) per stage, with a fingerprint.

A stage's results live in data/results/<stage>/: one parquet file per table,
facts.json and meta.json. The fingerprint covers the config, the data
checksum and the package source, so the report and the notebook can tell
whether saved results still match the code and settings that would
produce them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .tracking import _jsonable

SOURCE_DIR = Path(__file__).resolve().parent
LOCKFILE = config.PROJECT_ROOT / "uv.lock"


class StaleResultsError(RuntimeError):
    """Saved results are missing or were made with other code, data or settings."""


# Code that only presents saved results; changing it can't change them. (cli.py is
# not here: its stage commands decide part of what each stage saves.)
PRESENTATION_ONLY = {"report"}


def fingerprint(cfg: config.Config) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(cfg.as_dict(), sort_keys=True).encode())
    for path in sorted(SOURCE_DIR.rglob("*.py")):
        if path.relative_to(SOURCE_DIR).parts[0] in PRESENTATION_ONLY:
            continue
        h.update(path.relative_to(SOURCE_DIR).as_posix().encode())
        h.update(path.read_bytes())
    if LOCKFILE.exists():  # library versions can change results too
        h.update(LOCKFILE.read_bytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class Results:
    stage: str
    tables: dict[str, pd.DataFrame]
    facts: dict[str, Any]
    fingerprint: str


def results_dir(stage: str) -> Path:
    return config.DATA_DIR / "results" / stage


def save(
    stage: str, cfg: config.Config, tables: dict[str, pd.DataFrame], facts: dict[str, Any]
) -> Path:
    """Writes a stage's results atomically: the old results stay until the new ones are complete."""
    final = results_dir(stage)
    tag = uuid.uuid4().hex[:8]
    tmp = final.with_name(f"{final.name}.part-{tag}")
    tmp.mkdir(parents=True)
    for name, table in tables.items():
        table.to_parquet(tmp / f"{name}.parquet", index=False)
    meta = {"stage": stage, "fingerprint": fingerprint(cfg), "tables": sorted(tables)}
    (tmp / "facts.json").write_text(
        json.dumps(_jsonable(facts), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    old = final.with_name(f"{final.name}.old-{tag}")
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    return final


def load(stage: str, cfg: config.Config, *, check: bool = True) -> Results:
    path = results_dir(stage)
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise StaleResultsError(f"no saved results for {stage}: run `uv run icecream {stage}`")
    meta = json.loads(meta_path.read_text())
    current = fingerprint(cfg)
    if check and meta["fingerprint"] != current:
        raise StaleResultsError(
            f"saved {stage} results are out of date: run `uv run icecream {stage}` again"
        )
    tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in meta["tables"]}
    facts = json.loads((path / "facts.json").read_text())
    return Results(stage, tables, facts, meta["fingerprint"])

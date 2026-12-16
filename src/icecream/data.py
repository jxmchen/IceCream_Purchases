"""Download the data once, verify it, and load it as a typed table.

The file is stored exactly as downloaded in data/raw/, with its source and
checksum in data/raw/MANIFEST.json. Every load re-checks the checksum and the
data contract (schema.py), so a changed file stops the analysis instead of
quietly changing results.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pandera.errors

from . import config, schema
from .config import USER_AGENT, Config


class DataIntegrityError(RuntimeError):
    """The data file doesn't match its pinned checksum."""


class DataContractError(DataIntegrityError):
    """The file loads, but breaks the data contract (schema.py)."""

    def __init__(self, message: str, failures: list[str]) -> None:
        super().__init__(message)
        self.failures = failures


class DownloadError(RuntimeError):
    """The download failed after retries."""


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise DownloadError(f"refusing a non-HTTPS URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        body: bytes = response.read()
        return body


def fetch(
    cfg: Config,
    raw_dir: Path | None = None,
    *,
    download: Callable[[str], bytes] = _download,
    retries: int = 3,
    backoff_s: float = 2.0,
) -> Path:
    """Returns the cached data file, downloading it first if needed."""
    raw_dir = raw_dir or config.RAW_DIR
    dest = raw_dir / cfg.data.file
    if dest.exists():
        if sha256_of(dest.read_bytes()) != cfg.data.sha256:
            raise DataIntegrityError(f"{dest} doesn't match its pinned checksum")
        entry = _read_manifest(raw_dir).get(dest.name, {})
        if entry.get("sha256") != cfg.data.sha256 or entry.get("url") != cfg.data.url:
            _record(raw_dir, dest, cfg.data.url, fetched=False)
        return dest

    problem = ""
    for attempt in range(retries + 1):
        try:
            body = download(cfg.data.url)
        except urllib.error.HTTPError as e:
            if e.code < 500:  # a missing or forbidden file won't appear on retry
                raise DownloadError(f"couldn't download {cfg.data.url} (HTTP {e.code})") from e
            problem = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            problem = type(e).__name__
        else:
            if sha256_of(body) != cfg.data.sha256:
                raise DataIntegrityError("the downloaded file doesn't match its pinned checksum")
            raw_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            _record(raw_dir, dest, cfg.data.url)
            return dest
        if attempt < retries:
            time.sleep(backoff_s * 2**attempt)
    raise DownloadError(f"couldn't download {cfg.data.url} ({problem})")


def _read_manifest(raw_dir: Path) -> dict[str, dict[str, object]]:
    path = raw_dir / "MANIFEST.json"
    try:
        manifest = json.loads(path.read_text()) if path.exists() else {}
    except json.JSONDecodeError:
        return {}  # rewritten below; the checksum, not the manifest, guards the data
    return manifest if isinstance(manifest, dict) else {}


def _record(raw_dir: Path, dest: Path, url: str, *, fetched: bool = True) -> None:
    manifest = _read_manifest(raw_dir)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    manifest[dest.name] = {
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha256_of(dest.read_bytes()),
        # a file found already on disk has an unknown download time
        "fetched_at": now if fetched else None,
        "recorded_at": now,
    }
    path = raw_dir / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def parse(body: bytes, *, scoring: bool = False) -> pd.DataFrame:
    """Reads the CSV with explicit types and validates it against the data contract.

    Raises DataContractError, naming the failed checks, for any file that
    doesn't fit: wrong types, unknown values, broken cross-column rules.
    scoring=True uses the scoring contract (no base flavor required).
    """
    try:
        df = _read(body)
    except (ValueError, TypeError) as e:
        raise DataContractError(f"the file can't be read with the expected types: {e}", []) from e
    try:
        contract = schema.SCORING if scoring else schema.PURCHASES
        validated: pd.DataFrame = contract.validate(df, lazy=True)
    except pandera.errors.SchemaErrors as e:
        cases = e.failure_cases
        failures = sorted(
            {f"{col}: {chk}" for col, chk in zip(cases["column"], cases["check"], strict=True)}
        )
        raise DataContractError(
            "the data breaks its contract: " + "; ".join(failures[:8]), failures
        ) from e
    return validated


def _read(body: bytes) -> pd.DataFrame:
    df = pd.read_csv(
        io.BytesIO(body),
        dtype={
            "priceper1": "float64",
            "flavor_descr": "string",
            "size1_descr": "string",
            "household_id": "int64",
            "household_income": "int64",
            "household_size": "int64",
            "couponper1": "float64",
            "region": "string",
            "race": "string",
        },
        # the yes/no columns are written TRUE/FALSE; only cable TV has gaps, so only
        # its blanks count as missing (a flavor called "NA" stays a flavor)
        true_values=["TRUE", "True"],
        false_values=["FALSE", "False"],
        keep_default_na=False,
        na_values={"tvcable": ["", "NA"]},
    )
    if list(df.columns) != schema.COLUMNS:
        return df  # the contract reports the column mismatch
    for col in schema.FLAGS:
        values = df[col].dropna()
        if not values.map(lambda v: isinstance(v, bool)).all():
            raise TypeError(f"{col} has values other than TRUE/FALSE")
        df[col] = df[col].astype("boolean")
    return df


def load(cfg: Config, raw_dir: Path | None = None) -> pd.DataFrame:
    """The 21,974 purchases, checksum-verified and contract-checked."""
    raw_dir = raw_dir or config.RAW_DIR
    path = raw_dir / cfg.data.file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run icecream fetch` first")
    body = path.read_bytes()
    if sha256_of(body) != cfg.data.sha256:
        raise DataIntegrityError(f"{path} doesn't match its pinned checksum")
    return parse(body)

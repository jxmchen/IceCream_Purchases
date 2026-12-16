"""Shared fixtures: a small synthetic file in the real file's exact format."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from icecream import config, data, schema


def synthetic_csv(n_households: int = 60, seed: int = 0) -> bytes:
    """Rows shaped like the real data: households repeat, ~10% use coupons."""
    rng = np.random.default_rng(seed)
    rows = []
    for h in range(n_households):
        hh = {
            "household_id": 2_000_000 + h,
            "household_income": int(rng.choice(schema.INCOME_BRACKETS)),
            "household_size": int(rng.integers(1, 6)),
            "region": str(rng.choice(schema.REGIONS)),
            "married": bool(rng.random() < 0.6),
            "race": str(rng.choice(schema.RACES)),
            "hispanic_origin": bool(rng.random() < 0.05),
            "microwave": bool(rng.random() < 0.95),
            "dishwasher": bool(rng.random() < 0.75),
            "sfh": bool(rng.random() < 0.7),
            "internet": bool(rng.random() < 0.85),
            "tvcable": bool(rng.random() < 0.6),
        }
        coupon_user = rng.random() < 0.3
        for _ in range(int(rng.integers(1, 8))):
            size = "32.0 MLOZ" if rng.random() < 0.05 else "16.0 MLOZ"
            price = round(float(rng.normal(3.3, 0.5)) * (1.5 if size.startswith("32") else 1), 2)
            price = max(price, 0.5)
            use = bool(coupon_user and rng.random() < 0.6)
            coupon = round(min(price, float(rng.uniform(0.25, 1.5))), 2) if use else 0.0
            rows.append(
                {
                    "priceper1": price,
                    "flavor_descr": str(rng.choice(["VAN", "CHERRY GRCA", "PHISH FOOD", "COFFEE"])),
                    "size1_descr": size,
                    "usecoup": use,
                    "couponper1": coupon,
                    **hh,
                }
            )
    df = pd.DataFrame(rows)[schema.COLUMNS]
    out = df.to_csv(index=False).replace("True", "TRUE").replace("False", "FALSE")
    return out.encode()


@pytest.fixture(autouse=True)
def _outputs_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Run records and saved results from tests never land in the project's data/."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path_factory.mktemp("runs"))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path_factory.mktemp("data"))


REAL_DATA = config.RAW_DIR / config.load().data.file
needs_real_data = pytest.mark.skipif(not REAL_DATA.exists(), reason="real data not downloaded")


@pytest.fixture
def body() -> bytes:
    return synthetic_csv()


@pytest.fixture
def cfg(body: bytes) -> config.Config:
    """The real config, pointed at the synthetic file's checksum."""
    real = config.load()
    return replace(real, data=replace(real.data, sha256=data.sha256_of(body)))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small synthetic project: data in tmp, a config with light settings.

    Returns the config path; pass it to the CLI with --config.
    """
    body = synthetic_csv(n_households=250, seed=1)
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(config, "RAW_DIR", raw)
    text = config.CONFIG_FILE.read_text()
    text = text.replace(config.load().data.sha256, data.sha256_of(body))
    for old, new in [
        ("bootstrap = 2000", "bootstrap = 100"),
        ("mechanical_sims = 1000", "mechanical_sims = 100"),
        ("repeats = 5", "repeats = 1"),
        ("power_sims = 2000", "power_sims = 100"),
    ]:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "config.toml"
    path.write_text(text)
    (raw / config.load(path).data.file).write_bytes(body)
    return path

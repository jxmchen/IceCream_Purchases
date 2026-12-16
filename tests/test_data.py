from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message
from pathlib import Path

import pandas as pd
import pytest

from icecream import config, data, schema


def _edit(body: bytes, **changes: object) -> bytes:
    """The synthetic file with one row's values changed."""
    df = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)
    for col, value in changes.items():
        df.loc[0, col] = str(value)
    return df.to_csv(index=False).encode()


def test_parse_gives_typed_validated_frame(body: bytes) -> None:
    df = data.parse(body)
    assert list(df.columns) == schema.COLUMNS
    assert str(df["usecoup"].dtype) == "boolean"
    assert str(df["region"].dtype) == "string"
    assert (df["usecoup"] == (df["couponper1"] > 0)).all()


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"region": "North"}, "region: isin"),
        ({"household_income": 55_000}, "household_income: isin"),
        ({"priceper1": -1.0}, "priceper1: in_range"),
        ({"size1_descr": "8.0 MLOZ"}, "size1_descr: isin"),
        ({"flavor_descr": "VANILA"}, "flavor_descr: isin"),
        ({"usecoup": "TRUE", "couponper1": 0.0}, "usecoup must be true exactly"),
        ({"usecoup": "TRUE", "couponper1": 99.0}, "can't be worth more than the price"),
        ({"household_size": 9}, "household attributes must be the same"),
    ],
)
def test_contract_names_the_failed_check(
    body: bytes, change: dict[str, object], failed: str
) -> None:
    with pytest.raises(data.DataContractError) as err:
        data.parse(_edit(body, **change))
    assert any(failed in f for f in err.value.failures), err.value.failures


def test_contract_rejects_an_extra_column(body: bytes) -> None:
    df = pd.read_csv(io.BytesIO(body), dtype=str)
    df["store_id"] = "1"
    with pytest.raises(data.DataContractError):
        data.parse(df.to_csv(index=False).encode())


def test_contract_needs_the_base_flavor(body: bytes) -> None:
    with pytest.raises(data.DataContractError) as err:
        data.parse(body.replace(b",VAN,", b",COFFEE,"))
    assert any("base flavor" in f for f in err.value.failures)


def test_a_non_boolean_flag_is_a_contract_error(body: bytes) -> None:
    with pytest.raises(data.DataContractError, match="other than TRUE/FALSE"):
        data.parse(_edit(body, married="1"))


def test_missing_cable_tv_is_allowed(body: bytes) -> None:
    df = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)
    first = df["household_id"] == df.loc[0, "household_id"]
    df.loc[first, "tvcable"] = ""  # missing for a whole household, as in the real file
    parsed = data.parse(df.to_csv(index=False).encode())
    assert parsed["tvcable"].isna().sum() == first.sum()
    assert any("tvcable" in w for w in schema.warnings(parsed))


def test_zero_price_is_a_warning_not_an_error(body: bytes) -> None:
    df = data.parse(_edit(body, priceper1=0.0, usecoup="FALSE", couponper1=0.0))
    assert "1 purchases have a price of $0" in schema.warnings(df)


def test_fetch_downloads_verifies_and_records(
    tmp_path: Path, body: bytes, cfg: config.Config
) -> None:
    path = data.fetch(cfg, tmp_path, download=lambda _: body)
    assert path.read_bytes() == body
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest[cfg.data.file]["sha256"] == cfg.data.sha256
    # second call uses the cache: a downloader that fails proves it isn't called
    assert data.fetch(cfg, tmp_path, download=_fail) == path


def _fail(_: str) -> bytes:
    raise AssertionError("should not download")


def test_fetch_rejects_a_changed_file(tmp_path: Path, body: bytes, cfg: config.Config) -> None:
    with pytest.raises(data.DataIntegrityError):
        data.fetch(cfg, tmp_path, download=lambda _: body + b"\n")
    assert not (tmp_path / cfg.data.file).exists()


def test_fetch_refreshes_a_stale_or_broken_manifest(
    tmp_path: Path, body: bytes, cfg: config.Config
) -> None:
    (tmp_path / cfg.data.file).write_bytes(body)
    (tmp_path / "MANIFEST.json").write_text("{not json")
    data.fetch(cfg, tmp_path, download=_fail)
    entry = json.loads((tmp_path / "MANIFEST.json").read_text())[cfg.data.file]
    assert entry["sha256"] == cfg.data.sha256
    assert entry["fetched_at"] is None  # found on disk: download time unknown


def test_fetch_does_not_retry_a_missing_file(tmp_path: Path, cfg: config.Config) -> None:
    calls = []

    def missing(url: str) -> bytes:
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    with pytest.raises(data.DownloadError, match="404"):
        data.fetch(cfg, tmp_path, download=missing, retries=3, backoff_s=0)
    assert len(calls) == 1


def test_fetch_retries_then_gives_up(tmp_path: Path, cfg: config.Config) -> None:
    calls = []

    def flaky(url: str) -> bytes:
        calls.append(url)
        raise urllib.error.URLError("offline")

    with pytest.raises(data.DownloadError):
        data.fetch(cfg, tmp_path, download=flaky, retries=2, backoff_s=0)
    assert len(calls) == 3


def test_load_checks_the_checksum(tmp_path: Path, body: bytes, cfg: config.Config) -> None:
    (tmp_path / cfg.data.file).write_bytes(body)
    assert len(data.load(cfg, tmp_path)) > 0
    (tmp_path / cfg.data.file).write_bytes(body.replace(b"VAN", b"VAM", 1))
    with pytest.raises(data.DataIntegrityError):
        data.load(cfg, tmp_path)


def test_load_without_fetch_says_what_to_do(tmp_path: Path, cfg: config.Config) -> None:
    with pytest.raises(FileNotFoundError, match="icecream fetch"):
        data.load(cfg, tmp_path)


@pytest.mark.skipif(
    not (config.RAW_DIR / config.load().data.file).exists(), reason="real data not downloaded"
)
def test_real_data_matches_the_known_shape() -> None:
    df = data.load(config.load())
    assert df.shape == (21_974, 17)
    assert df["household_id"].nunique() == 6_385
    assert set(df["flavor_descr"]) >= {"VAN"}

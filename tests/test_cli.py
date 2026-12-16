from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from icecream import cli, config, data


def test_help_lists_stages(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "fetch" in out
    assert "validate" in out


def test_validate_without_data_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = data.load
    monkeypatch.setattr(data, "load", lambda cfg: original(cfg, tmp_path))
    assert cli.main(["validate"]) == 1
    assert "icecream fetch" in capsys.readouterr().err


def test_describe_then_infer_end_to_end(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", str(project)]
    assert cli.main([*args, "infer"]) == 1  # needs describe first
    assert "icecream describe" in capsys.readouterr().err
    assert cli.main([*args, "describe"]) == 0
    assert "Purchases with a coupon" in capsys.readouterr().out
    assert cli.main([*args, "infer"]) == 0
    out = capsys.readouterr().out
    assert "2020 model re-run" in out
    assert "Higher income pays more" in out


def test_train_then_score(
    project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--config", str(project)]
    assert cli.main([*args, "train"]) == 0
    out = capsys.readouterr().out
    assert "; shipped" in out  # history makes the synthetic coupon users easy to find
    sample = tmp_path / "few.csv"
    lines = (config.RAW_DIR / config.load(project).data.file).read_text().splitlines()
    rows = [ln for ln in lines[1:] if ",VAN," not in ln][:30]
    sample.write_text("\n".join([lines[0], *reversed(rows)]) + "\n")
    scores = tmp_path / "scores.csv"
    assert cli.main([*args, "score", "--input", str(sample), "--output", str(scores)]) == 0
    got = pd.read_csv(scores)
    expected = pd.read_csv(sample).groupby("household_id").size()
    assert (got.set_index("household_id")["purchases"] == expected).all()
    assert got["coupon_propensity"].between(0, 1).all()


def test_within_design_robust(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", str(project)]
    assert cli.main([*args, "robust"]) == 1  # needs train first
    assert "icecream train" in capsys.readouterr().err
    for stage in ["describe", "infer", "train", "within", "design", "robust"]:
        assert cli.main([*args, stage]) == 0, stage
    out = capsys.readouterr().out
    assert "households per arm" in out
    assert "conclusions that change" in out

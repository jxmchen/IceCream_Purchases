from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from icecream import cli, config, data, registry, store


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
    # the report: settings other than the defaults never overwrite the committed docs
    docs_before = {p: p.stat().st_mtime for p in config.DOCS_DIR.rglob("*") if p.is_file()}
    assert cli.main([*args, "report"]) == 0
    report = config.DATA_DIR / "report"
    assert len(list((report / "figures").glob("*.png"))) == 20
    text = (report / "results.md").read_text()
    for heading in ["## Data", "## Q1", "## Q2", "## Q3", "## Q4", "## Q5", "## Robustness"]:
        assert heading in text
    assert "# Model card" in (report / "model_card.md").read_text()
    assert {p: p.stat().st_mtime for p in config.DOCS_DIR.rglob("*") if p.is_file()} == docs_before
    # a model card from other settings is refused rather than paired with these results
    card_path = registry.model_dir() / "card.json"
    card = json.loads(card_path.read_text())
    card["config"]["analysis"]["repeats"] = 99
    card_path.write_text(json.dumps(card))
    assert cli.main([*args, "report"]) == 1
    assert "trained with other settings" in capsys.readouterr().err


def test_repeats_flag_overrides_the_config(project: Path) -> None:
    args = ["--config", str(project), "--repeats", "2"]
    assert cli.main([*args, "describe"]) == 0
    with pytest.raises(store.StaleResultsError):  # saved under a different config
        store.load("describe", config.load(project))

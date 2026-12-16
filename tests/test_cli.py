from __future__ import annotations

from pathlib import Path

import pytest

from icecream import cli, data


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

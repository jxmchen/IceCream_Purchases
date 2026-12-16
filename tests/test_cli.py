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

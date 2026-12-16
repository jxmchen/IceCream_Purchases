from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from icecream import config, store


def test_round_trip_keeps_tables_and_facts() -> None:
    cfg = config.load()
    table = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    store.save("demo", cfg, {"t": table}, {"n": 2, "nested": {"x": 0.5}})
    got = store.load("demo", cfg)
    pd.testing.assert_frame_equal(got.tables["t"], table)
    assert got.facts == {"n": 2, "nested": {"x": 0.5}}


def test_changed_settings_make_results_stale() -> None:
    cfg = config.load()
    store.save("demo", cfg, {}, {})
    other = cfg.with_overrides(seed=cfg.analysis.seed + 1)
    with pytest.raises(store.StaleResultsError, match="out of date"):
        store.load("demo", other)
    assert store.load("demo", other, check=False).stage == "demo"


def test_changed_data_makes_results_stale() -> None:
    cfg = config.load()
    store.save("demo", cfg, {}, {})
    with pytest.raises(store.StaleResultsError):
        store.load("demo", replace(cfg, data=replace(cfg.data, sha256="0" * 64)))


def test_missing_results_say_what_to_run() -> None:
    with pytest.raises(store.StaleResultsError, match="icecream nothing"):
        store.load("nothing", config.load())


def test_saving_again_replaces_old_tables() -> None:
    cfg = config.load()
    store.save("demo", cfg, {"old": pd.DataFrame({"a": [1]})}, {})
    store.save("demo", cfg, {"new": pd.DataFrame({"a": [1]})}, {})
    assert set(store.load("demo", cfg).tables) == {"new"}
    assert not (store.results_dir("demo") / "old.parquet").exists()


def test_a_failed_save_keeps_the_previous_results(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config.load()
    store.save("demo", cfg, {"t": pd.DataFrame({"a": [1]})}, {"run": 1})

    def broken(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m, pytest.raises(OSError, match="disk full"):
        m.setattr(pd.DataFrame, "to_parquet", broken)
        store.save("demo", cfg, {"t": pd.DataFrame({"a": [2]})}, {"run": 2})
    assert store.load("demo", cfg).facts == {"run": 1}

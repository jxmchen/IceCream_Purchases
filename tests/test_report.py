from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from icecream import config
from icecream.report import figures, results


def test_table_formats_floats_and_custom_columns() -> None:
    df = pd.DataFrame({"a": ["x"], "b": [0.12345], "c": [np.nan], "d": [3]})
    out = results.table(df, {"d": "{:,}".format})
    assert out.splitlines()[0] == "| a | b | c | d |"
    assert out.splitlines()[2] == "| x | 0.123 |  | 3 |"


def test_interval_and_p_value_text() -> None:
    assert results.interval(1.0, 0.5, 1.5, "{:+.1f}") == "+1.0 [+0.5, +1.5]"
    assert results.interval(0.5, np.nan, np.nan) == "0.500"
    assert results.interval(np.nan, 0, 1) == ""
    assert results.p_value(0.0001) == "<0.001"
    assert results.p_value(0.0123) == "0.012"


def test_robustness_values_come_back_as_numbers() -> None:
    assert results._number("0.25") == 0.25
    assert results._number("more than arithmetic") == "more than arithmetic"


def test_calibration_table_is_wide_by_decile() -> None:
    cal = pd.DataFrame(
        {
            "model": ["a", "a", "b", "b"],
            "predicted": [0.1, 0.2, 0.3, 0.4],
            "observed": [0.11, 0.21, 0.31, 0.41],
        }
    )
    wide = results.calibration_wide(cal)
    assert list(wide.columns) == ["Decile", "a", "b"]
    assert wide.iloc[1]["b"] == "0.400 / 0.410"


def test_colors_follow_the_feature_set() -> None:
    for theme in figures.THEMES:
        assert figures.model_color(theme, "base rate") == theme.reference
        assert figures.model_color(theme, "logistic, demographics") == theme.blue
        assert figures.model_color(theme, "boosting, + history") == theme.orange


def test_minus_signs() -> None:
    assert figures.minus("-1.5") == chr(0x2212) + "1.5"


def test_readme_figures_exist_in_both_themes() -> None:
    readme = (config.PROJECT_ROOT / "README.md").read_text()
    used = set(re.findall(r"docs/figures/([\w-]+)\.png", readme))
    stems = {u.removesuffix("-dark") for u in used}
    assert stems, "the README shows no figures"
    for stem in stems:
        for name in (f"{stem}.png", f"{stem}-dark.png"):
            assert name in {f"{u}.png" for u in used}, f"README lacks {name}"
            assert (config.DOCS_DIR / "figures" / name).exists(), name


def test_readme_links_resolve() -> None:
    readme = (config.PROJECT_ROOT / "README.md").read_text()
    for target in re.findall(r"\]\(((?!https?:)[^)#]+)", readme):
        assert (config.PROJECT_ROOT / target).exists(), target


def test_generated_docs_say_so() -> None:
    for name in ("results.md", "model_card.md"):
        text = (config.DOCS_DIR / name).read_text()
        assert "do not edit by hand" in text
        assert not re.search(r"/Users/|/home/", text)


def test_notebook_charts_draw(tmp_path: Path) -> None:
    from icecream import data
    from icecream import features as feat
    from icecream.report import explore

    from .conftest import synthetic_csv

    df = feat.prepare(data.parse(synthetic_csv(n_households=120, seed=4)))
    for chart in (explore.price_chart, explore.trips_chart, explore.flavors_chart):
        assert chart(df, tmp_path).exists()
    assert explore.coupon_rate_chart(df, tmp_path).exists()


MINUS = chr(0x2212)

# README numbers that are derived rather than printed in the generated docs, with where from
DERIVED = {
    "80%": "the power target, configs/default.toml [experiment] power = 0.8",
    "11%": "717 of 6,385 households; 100% - 88.8% of rows kept by check 5",
}


def _numbers(text: str) -> list[str]:
    return re.findall(r"(?<![\w.])[-+]?\d[\d,]*\.\d+%?|(?<![\w.])\d[\d,]*%", text)


def _value(token: str) -> tuple[float, int]:
    """A token's value (percents as fractions) and its number of decimals."""
    plain = token.replace(",", "").rstrip("%")
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    value = float(plain) / (100 if token.endswith("%") else 1)
    return value, decimals + (2 if token.endswith("%") else 0)


def test_every_readme_number_is_in_the_generated_docs() -> None:
    """Each number in the README prose and tables appears in docs/results.md or the
    model card, at the README's precision (charts' alt text and code are skipped)."""
    readme = (config.PROJECT_ROOT / "README.md").read_text().replace(MINUS, "-")
    readme = re.sub(r"```.*?```|<picture>.*?</picture>", "", readme, flags=re.S)
    generated = "".join((config.DOCS_DIR / n).read_text() for n in ("results.md", "model_card.md"))
    values = [_value(t)[0] for t in _numbers(generated.replace(MINUS, "-"))]
    missing = []
    for token in set(_numbers(readme)) - set(DERIVED):
        value, decimals = _value(token)
        if not any(round(abs(v), decimals) == round(abs(value), decimals) for v in values):
            missing.append(token)
    assert missing == []


def test_fingerprint_ignores_presentation_code_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from icecream import store

    src = tmp_path / "icecream"
    (src / "report").mkdir(parents=True)
    (src / "coupons.py").write_text("A = 1\n")
    (src / "report" / "figures.py").write_text("B = 1\n")
    monkeypatch.setattr(store, "SOURCE_DIR", src)
    cfg = config.load()
    before = store.fingerprint(cfg)
    (src / "report" / "figures.py").write_text("B = 2\n")
    assert store.fingerprint(cfg) == before
    (src / "coupons.py").write_text("A = 2\n")
    assert store.fingerprint(cfg) != before

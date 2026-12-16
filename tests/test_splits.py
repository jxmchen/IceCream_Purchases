from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from icecream import splits


@pytest.fixture
def households() -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.integers(0, 120, size=600))


def test_no_household_is_on_both_sides(households: pd.Series) -> None:
    g = households.to_numpy()
    for f in splits.grouped_folds(households, folds=5, repeats=3, seed=1):
        assert not set(g[f.train]) & set(g[f.test])


def test_each_repeat_tests_every_row_once(households: pd.Series) -> None:
    for r in range(2):
        tested = np.concatenate(
            [
                f.test
                for f in splits.grouped_folds(households, folds=4, repeats=2, seed=7)
                if f.repeat == r
            ]
        )
        assert sorted(tested) == list(range(len(households)))


def test_folds_are_seeded_and_repeats_differ(households: pd.Series) -> None:
    a = [f.test for f in splits.grouped_folds(households, folds=5, repeats=2, seed=3)]
    b = [f.test for f in splits.grouped_folds(households, folds=5, repeats=2, seed=3)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(np.sort(a[0]), np.sort(a[5]))


def test_overlap_is_caught() -> None:
    groups = np.array([1, 1, 2, 2])
    with pytest.raises(splits.LeakageError):
        splits.check_disjoint(groups, np.array([0, 2]), np.array([1, 3]))


def test_folds_have_equal_household_counts(households: pd.Series) -> None:
    g = households.to_numpy()
    sizes = [
        len(set(g[f.test])) for f in splits.grouped_folds(households, folds=4, repeats=1, seed=0)
    ]
    assert max(sizes) - min(sizes) <= 1

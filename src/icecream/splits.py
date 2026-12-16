"""Household-grouped cross-validation.

A household's purchases are never split between training and test data:
otherwise a model would be tested partly on households it has already seen,
which is the most common leak in customer data.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


class LeakageError(AssertionError):
    """A household appears in both training and test rows."""


@dataclass(frozen=True)
class Fold:
    repeat: int
    fold: int
    train: np.ndarray  # positional row indices
    test: np.ndarray


def repeat_seed(seed: int, repeat: int) -> int:
    """The seed for one repeat: distinct per repeat, the same on every run."""
    return seed * 1_000 + repeat


def grouped_folds(households: pd.Series, *, folds: int, repeats: int, seed: int) -> Iterator[Fold]:
    """Repeated GroupKFold: each repeat shuffles households differently.

    With shuffle=True, sklearn gives every fold the same number of households
    (row counts vary, about +-5% here) instead of balancing rows; equal
    household counts match the household-based Nadeau-Bengio correction.
    """
    groups = households.to_numpy()
    dummy = np.zeros(len(groups))
    for r in range(repeats):
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=repeat_seed(seed, r))
        for k, (train, test) in enumerate(splitter.split(dummy, groups=groups)):
            check_disjoint(groups, train, test)
            yield Fold(r, k, train, test)


def check_disjoint(groups: np.ndarray, train: np.ndarray, test: np.ndarray) -> None:
    shared = np.intersect1d(groups[train], groups[test])
    if shared.size:
        raise LeakageError(f"{shared.size} households are in both training and test data")

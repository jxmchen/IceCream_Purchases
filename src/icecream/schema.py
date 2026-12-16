"""The data contract: what a purchase row must look like.

Checked at every load (pandera). A file with a renamed column, a new region
code, a negative price or a coupon larger than the price fails here, before
any model sees it. Soft issues (e.g. a $0 price) are reported as warnings by
`warnings()` instead of failing.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

COLUMNS = [
    "priceper1",
    "flavor_descr",
    "size1_descr",
    "household_id",
    "household_income",
    "household_size",
    "usecoup",
    "couponper1",
    "region",
    "married",
    "race",
    "hispanic_origin",
    "microwave",
    "dishwasher",
    "sfh",
    "internet",
    "tvcable",
]
HOUSEHOLD_COLUMNS = [
    "household_income",
    "household_size",
    "region",
    "married",
    "race",
    "hispanic_origin",
    "microwave",
    "dishwasher",
    "sfh",
    "internet",
    "tvcable",
]
FLAGS = [
    "usecoup",
    "married",
    "hispanic_origin",
    "microwave",
    "dishwasher",
    "sfh",
    "internet",
    "tvcable",
]
BASE_FLAVOR = "VAN"
# the 50 flavor codes in the pinned file; a new or misspelled code fails the contract
FLAVORS = [
    "AMERICONE DREAM",
    "BANANA SPLIT",
    "BLACK & TAN",
    "BROWNIE BATTER",
    "BUTTER PECAN",
    "CAKE BATTER",
    "CHC",
    "CHC ALMOND NOUGAT",
    "CHC CHIP C-DH",
    "CHC FUDGE BROWNIE",
    "CHERRY GRCA",
    "CHUBBY HUBBY",
    "CHUNKY MONKEY",
    "CINNAMON BUNS",
    "COFFEE",
    "CREME BRULEE",
    "DOUBLE CHC FUDGE SWR",
    "DUBLIN MUDSLIDE",
    "FOSSIL FUEL",
    "HALF BAKED",
    "HEATH CANDY EVERYTHING BUT THE",
    "HEATH COFFEE CRUNCH",
    "HEATH CRUNCH",
    "IMAGINE WHIRLED PEACE",
    "KARAMEL SUTRA",
    "MAGIC BROWNIES",
    "MINT CHC CHUNK",
    "NEAPOLITAN DYNAMITE",
    "NEW YORK SUPER FUDGE CHUNK",
    "OATMEAL COOKIE CHUNK",
    "ONE CSK BROWNIE",
    "OXFORD MINT CHC COOKIE",
    "PB CUP",
    "PB TRUFFLE",
    "PHISH FOOD",
    "PISTACHIO PISTACHIO",
    "PUMPKIN CSK",
    "RSP CHC CHUNK",
    "SMORES",
    "STR",
    "STR CSK",
    "STRAWBERRIES & CREAM",
    "SWEET CREAM & COOKIES",
    "TRIPLE CARAMEL CHUNK",
    "TURTLE SOUP",
    "VAN",
    "VAN CARAMEL FUDGE",
    "VERMONTY PYTHON",
    "W-N-C-P-C",
    "WHITE RUSSIAN",
]
SIZES = ["16.0 MLOZ", "32.0 MLOZ"]
REGIONS = ["East", "Central", "South", "West"]
RACES = ["white", "black", "asian", "other"]
# household income is recorded in brackets (dollars per year)
INCOME_BRACKETS = [
    40_000,
    50_000,
    60_000,
    70_000,
    80_000,
    110_000,
    130_000,
    150_000,
    160_000,
    170_000,
    180_000,
    190_000,
    210_000,
    230_000,
    240_000,
    260_000,
    280_000,
    300_000,
    310_000,
]


def _flag(nullable: bool = False) -> pa.Column:
    return pa.Column("boolean", nullable=nullable)


_ROW_CHECKS = [
    pa.Check(
        lambda df: df["usecoup"] == (df["couponper1"] > 0),
        error="usecoup must be true exactly when a coupon value is recorded",
    ),
    pa.Check(
        lambda df: df["couponper1"] <= df["priceper1"],
        error="a coupon can't be worth more than the price",
    ),
    pa.Check(
        lambda df: (
            df.groupby("household_id")[HOUSEHOLD_COLUMNS].nunique(dropna=False).max() <= 1
        ).all(),
        error="household attributes must be the same on every row of a household",
    ),
]
_BASE_FLAVOR_CHECK = pa.Check(
    lambda df: (df["flavor_descr"] == BASE_FLAVOR).any(),
    error=f"the base flavor {BASE_FLAVOR} must be present",
)
_COLUMNS = {
    "priceper1": pa.Column(float, pa.Check.in_range(0, 20)),
    "flavor_descr": pa.Column("string", pa.Check.isin(FLAVORS)),
    "size1_descr": pa.Column("string", pa.Check.isin(SIZES)),
    "household_id": pa.Column(int, pa.Check.gt(0)),
    "household_income": pa.Column(int, pa.Check.isin(INCOME_BRACKETS)),
    "household_size": pa.Column(int, pa.Check.in_range(1, 20)),
    "usecoup": _flag(),
    "couponper1": pa.Column(float, pa.Check.ge(0)),
    "region": pa.Column("string", pa.Check.isin(REGIONS)),
    "married": _flag(),
    "race": pa.Column("string", pa.Check.isin(RACES)),
    "hispanic_origin": _flag(),
    "microwave": _flag(),
    "dishwasher": _flag(),
    "sfh": _flag(),
    "internet": _flag(),
    "tvcable": _flag(nullable=True),
}

# the analysis data: everything above, plus the base flavor the regressions compare against
PURCHASES = pa.DataFrameSchema(
    _COLUMNS, checks=[*_ROW_CHECKS, _BASE_FLAVOR_CHECK], strict=True, ordered=True, coerce=False
)
# purchases sent for scoring: the same rules, but any subset of flavors is fine
SCORING = pa.DataFrameSchema(_COLUMNS, checks=_ROW_CHECKS, strict=True, ordered=True, coerce=False)


def warnings(df: pd.DataFrame) -> list[str]:
    """Things that are allowed but worth knowing before any analysis."""
    out = []
    zero = int((df["priceper1"] == 0).sum())
    if zero:
        out.append(f"{zero} purchases have a price of $0")
    missing = df.isna().sum()
    for col, n in missing[missing > 0].items():
        out.append(f"{col}: {int(n)} missing values")
    return out

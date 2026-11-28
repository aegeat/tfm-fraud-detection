"""Tests de src/data.py con datos sintéticos (no dependen del dataset real)."""
import numpy as np
import pandas as pd
import pytest

from src.data import MISSING_AS_MINUS_ONE, MISSING_AS_NEGATIVE, missing_to_nan, split_by_month


def make_df():
    df = pd.DataFrame({"month": [0, 3, 4, 5, 6, 7]})
    for col in MISSING_AS_MINUS_ONE:
        df[col] = [-1, 5, 7, -1, 2, 3]
    df["intended_balcon_amount"] = [-3.0, 0.0, 1.5, -0.1, 2.0, 9.0]
    return df


def test_missing_to_nan_converts_documented_missing():
    out = missing_to_nan(make_df())
    for col in MISSING_AS_MINUS_ONE:
        assert out[col].isna().tolist() == [True, False, False, True, False, False]
    # el 0 NO es ausente; solo los negativos
    assert out["intended_balcon_amount"].isna().tolist() == [True, False, False, True, False, False]


def test_missing_to_nan_does_not_modify_input():
    df = make_df()
    missing_to_nan(df)
    assert (df[MISSING_AS_MINUS_ONE[0]] == -1).sum() == 2


def test_split_by_month_partitions():
    train, val, test = split_by_month(make_df())
    assert train["month"].tolist() == [0, 3, 4]
    assert val["month"].tolist() == [5]
    assert test["month"].tolist() == [6, 7]


def test_split_by_month_fails_on_unassigned_month():
    df = make_df()
    df.loc[0, "month"] = 9
    with pytest.raises(AssertionError):
        split_by_month(df)

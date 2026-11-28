"""Tests de src/preprocessing.py con datos sintéticos."""
import pandas as pd

from src.preprocessing import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    DROP_COLUMNS,
    MISSING_COLUMNS,
    TARGET,
    prepare_gbdt,
    prepare_logreg,
    split_features_target,
)


def make_split():
    def frame(cats, n):
        df = pd.DataFrame({"x": range(n), "month": 0, "device_fraud_count": 0, TARGET: 0})
        for col in CATEGORICAL_COLUMNS:
            df[col] = cats
        return df

    train = frame(["B", "A", "A"], 3)
    val = frame(["A", "B"], 2)
    test = frame(["B", "Z"], 2)  # "Z" no existe en train
    return train, val, test


def test_split_features_target():
    train, _, _ = make_split()
    X, y = split_features_target(train)
    assert not set(DROP_COLUMNS) & set(X.columns)
    assert y.name == TARGET and len(y) == len(X)


def test_prepare_gbdt_same_categories_in_all_splits():
    X_train, X_val, X_test = prepare_gbdt(*make_split())
    for col in CATEGORICAL_COLUMNS:
        assert list(X_train[col].cat.categories) == ["A", "B"]
        assert X_val[col].dtype == X_train[col].dtype == X_test[col].dtype


def test_prepare_gbdt_unseen_category_becomes_nan():
    _, _, X_test = prepare_gbdt(*make_split())
    assert X_test["device_os"].isna().tolist() == [False, True]


def test_prepare_gbdt_does_not_modify_inputs():
    splits = make_split()
    prepare_gbdt(*splits)
    assert not isinstance(splits[0]["device_os"].dtype, pd.CategoricalDtype)


def make_numeric_split():
    """Splits con todas las columnas del BAF (valores sintéticos) para la logística."""

    def frame(x, cats):
        n = len(x)
        df = pd.DataFrame({"month": 0, "device_fraud_count": 0, TARGET: 0, "income": x})
        for col in MISSING_COLUMNS:
            df[col] = [float(v) for v in x]
        df.loc[0, MISSING_COLUMNS[0]] = float("nan")  # un ausente en la primera fila
        for col in BINARY_COLUMNS:
            df[col] = [i % 2 for i in range(n)]
        for col in CATEGORICAL_COLUMNS:
            df[col] = cats
        return df

    return frame([1, 2, 3, 4], ["A", "B", "A", "B"]), frame([5, 6], ["A", "B"]), frame([7, 8], ["A", "Z"])


def test_prepare_logreg_no_nan_and_fit_only_on_train():

    X_train, X_val, X_test, _ = prepare_logreg(*make_numeric_split())
    assert not X_train.isna().any().any() and not X_val.isna().any().any()
    # estandarizado con train: media 0 en train, pero no en test (valores mayores)
    assert abs(X_train["income"].mean()) < 1e-9
    assert X_test["income"].mean() > 1


def test_prepare_logreg_missing_indicator_and_binary_untouched():

    X_train, _, _, _ = prepare_logreg(*make_numeric_split())
    indicators = [c for c in X_train.columns if c.startswith("missingindicator_")]
    assert len(indicators) == len(MISSING_COLUMNS)
    assert X_train[indicators[0]].tolist() == [1, 0, 0, 0]
    for col in BINARY_COLUMNS:
        assert X_train[col].isin([0, 1]).all()


def test_prepare_logreg_unseen_category_is_all_zeros():

    _, _, X_test, _ = prepare_logreg(*make_numeric_split())
    os_cols = [c for c in X_test.columns if c.startswith("device_os_")]
    assert X_test.loc[X_test.index[1], os_cols].sum() == 0

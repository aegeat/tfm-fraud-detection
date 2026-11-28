"""Tests de src/preprocessing.py con datos sintéticos."""
import numpy as np
import pandas as pd

from src.preprocessing import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    DROP_COLUMNS,
    MISSING_COLUMNS,
    TARGET,
    prepare_gbdt,
    prepare_logreg,
    prepare_nn,
    prepare_rf,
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


def test_prepare_nn_shapes_and_no_nan():
    train, val, test, cards = prepare_nn(*make_numeric_split())
    n_cont = 1 + len(MISSING_COLUMNS)  # income + 6 columnas con ausentes (todas continuas)
    n_discrete = len(CATEGORICAL_COLUMNS) + len(MISSING_COLUMNS) + len(BINARY_COLUMNS)
    assert train.X_num.shape == (4, n_cont) and train.X_num.dtype == np.float32
    assert train.X_cat.shape == (4, n_discrete) and train.X_cat.dtype == np.int64
    assert not np.isnan(train.X_num).any() and not np.isnan(test.X_num).any()
    # categóricas: A, B + desconocida; indicadores y binarias: 0/1
    assert cards == [3] * len(CATEGORICAL_COLUMNS) + [2] * (len(MISSING_COLUMNS) + len(BINARY_COLUMNS))
    # todos los índices caben en su cardinalidad (lo exige el one-hot)
    for split in (train, val, test):
        assert (split.X_cat < np.array(cards)).all() and (split.X_cat >= 0).all()


def test_prepare_nn_missing_goes_to_zero_with_indicator():
    train, _, _, _ = prepare_nn(*make_numeric_split())
    first_missing = 1  # columna de X_num de MISSING_COLUMNS[0] (tras income)
    assert train.X_num[0, first_missing] == 0  # el NaN de la fila 0 -> 0
    indicator = len(CATEGORICAL_COLUMNS)  # primer indicador de ausencia en X_cat
    assert train.X_cat[:, indicator].tolist() == [1, 0, 0, 0]


def test_prepare_nn_unknown_category_is_zero():
    train, val, test, _ = prepare_nn(*make_numeric_split())
    n_cat = len(CATEGORICAL_COLUMNS)
    assert test.X_cat[1, :n_cat].tolist() == [0] * n_cat  # "Z" no visto
    assert set(train.X_cat[:, :n_cat].ravel()) == {1, 2}
    assert val.X_cat[0, :n_cat].min() >= 1


def test_prepare_rf_integer_codes_and_unseen_is_nan():
    X_train, X_val, X_test = prepare_rf(*make_split())
    # train tiene categorías ["A", "B"] -> códigos 0 y 1
    assert X_train["device_os"].tolist() == [1, 0, 0]
    assert X_val["device_os"].tolist() == [0, 1]
    assert X_test["device_os"].isna().tolist() == [False, True]  # "Z" no visto
    assert not isinstance(X_train["device_os"].dtype, pd.CategoricalDtype)

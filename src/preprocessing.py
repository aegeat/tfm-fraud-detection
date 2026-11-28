"""Preprocesamiento por familia de modelos. Todo se ajusta solo con train."""
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler

from src.data import MISSING_AS_MINUS_ONE, MISSING_AS_NEGATIVE

TARGET = "fraud_bool"

# Columnas que no son variables de entrada (ver docs/decisiones.md)
DROP_COLUMNS = [TARGET, "month", "device_fraud_count"]

CATEGORICAL_COLUMNS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]

# Variables 0/1: no se estandarizan (decisión del 2026-11-27)
BINARY_COLUMNS = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]

# Variables con ausentes: reciben un indicador de ausencia 0/1
MISSING_COLUMNS = MISSING_AS_MINUS_ONE + MISSING_AS_NEGATIVE


def split_features_target(df):
    """Separa un DataFrame en variables de entrada X y objetivo y."""
    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]
    return X, y


def prepare_gbdt(train, val, test):
    """Prepara X de train, val y test para XGBoost y LightGBM.

    Las categóricas pasan a dtype `category` con las categorías de train, iguales
    en los tres conjuntos. Así los códigos enteros internos coinciden y el modelo
    no ve codificaciones distintas según la partición. Una categoría que no esté
    en train queda como NaN (el árbol la trata como ausente). Sin escalado y con
    los NaN tal cual: los GBDT los gestionan de forma nativa.
    """
    X_train, X_val, X_test = (split_features_target(df)[0] for df in (train, val, test))

    for col in CATEGORICAL_COLUMNS:
        categories = sorted(X_train[col].unique())
        for X in (X_train, X_val, X_test):
            # Se pasa a NaN de forma explícita lo no visto en train: pandas
            # deprecia hacerlo implícitamente al crear la categórica
            known = X[col].where(X[col].isin(categories))
            X[col] = pd.Categorical(known, categories=categories)

    return X_train, X_val, X_test


def prepare_logreg(train, val, test):
    """Prepara X de train, val y test para la regresión logística.

    - Numéricas continuas/discretas: mediana de train para los NaN y estandarización.
    - Indicadores de ausencia (0/1) de las variables con ausentes, sin estandarizar.
    - Binarias: tal cual.
    - Categóricas: one-hot de todas las categorías de train; una categoría no vista
      queda con todo ceros.
    Todo se ajusta solo con train. Devuelve los tres DataFrames y el transformador
    ajustado.
    """
    X_train, X_val, X_test = (split_features_target(df)[0] for df in (train, val, test))

    continuous = [c for c in X_train.columns if c not in CATEGORICAL_COLUMNS + BINARY_COLUMNS]
    preprocessor = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), continuous),
            ("missing", MissingIndicator(features="all"), MISSING_COLUMNS),
            ("bin", "passthrough", BINARY_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    X_train = preprocessor.fit_transform(X_train)
    return X_train, preprocessor.transform(X_val), preprocessor.transform(X_test), preprocessor


class NNSplit(NamedTuple):
    """Entradas de una partición para las redes."""

    X_num: np.ndarray  # float32 (n, n_continuas): cuantiles
    X_cat: np.ndarray  # int64 (n, 5 + 6 + 6): categóricas, indicadores de ausencia y binarias


def prepare_nn(train, val, test, n_quantiles=1000):
    """Prepara las entradas de MLP, TabM y FT-Transformer (mismo tratamiento).

    - X_num, numéricas continuas/discretas: QuantileTransformer a normal ajustado
      con train (sin submuestreo, para que sea determinista). Los NaN se conservan
      al transformar y se rellenan con 0, el centro de la normal.
    - X_cat, todo lo discreto, como índices enteros (los modelos lo pasan a one-hot):
      - categóricas: 1..k según train; 0 reservado para "desconocida";
      - indicadores de ausencia 0/1, para que la red distinga un 0 real de un ausente;
      - binarias 0/1.
      Indicadores y binarias van en X_cat, y no en X_num, como en el código oficial
      de TabM: así no pasan por los embeddings de numéricas.
    Devuelve (train, val, test, cardinalities): tres NNSplit y el número de valores
    posibles de cada columna de X_cat (k + 1 en las categóricas; 2 en las 0/1).
    """
    X_train, X_val, X_test = (split_features_target(df)[0] for df in (train, val, test))
    continuous = [c for c in X_train.columns if c not in CATEGORICAL_COLUMNS + BINARY_COLUMNS]

    quantile = QuantileTransformer(
        n_quantiles=min(n_quantiles, len(X_train)),
        output_distribution="normal",
        subsample=None,
    ).fit(X_train[continuous])
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
        X_train[CATEGORICAL_COLUMNS]
    )

    def transform(X):
        X_num = np.nan_to_num(quantile.transform(X[continuous]), nan=0.0).astype(np.float32)
        # unknown_value=-1 -> tras sumar 1 queda en 0; las conocidas pasan a 1..k
        categorical = ordinal.transform(X[CATEGORICAL_COLUMNS]) + 1
        missing = X[MISSING_COLUMNS].isna().to_numpy()
        binary = X[BINARY_COLUMNS].to_numpy()
        X_cat = np.hstack([categorical, missing, binary]).astype(np.int64)
        return NNSplit(X_num, X_cat)

    cardinalities = [len(cats) + 1 for cats in ordinal.categories_]
    cardinalities += [2] * (len(MISSING_COLUMNS) + len(BINARY_COLUMNS))
    return transform(X_train), transform(X_val), transform(X_test), cardinalities


def prepare_rf(train, val, test):
    """Prepara X de train, val y test para Random Forest.

    Parte de `prepare_gbdt` (categorías fijadas con train) y sustituye cada
    categórica por su código entero (0..k-1). Una categoría no vista en train
    queda como NaN, que Random Forest admite de forma nativa (scikit-learn >= 1.4).
    Las numéricas se dejan tal cual, sin escalado.
    """
    splits = prepare_gbdt(train, val, test)
    for X in splits:
        for col in CATEGORICAL_COLUMNS:
            codes = X[col].cat.codes.astype("float64")
            X[col] = codes.where(codes >= 0)  # el código -1 de pandas = NaN
    return splits

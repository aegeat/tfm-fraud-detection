"""Preprocesamiento por familia de modelos. Todo se ajusta solo con train."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

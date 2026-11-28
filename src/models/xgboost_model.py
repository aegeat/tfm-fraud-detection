"""XGBoost (contendiente GBDT)."""
from xgboost import XGBClassifier

from src.models.common import MAX_ROUNDS, PATIENCE, suggest_optional_loguniform, suggest_pos_weight
from src.preprocessing import prepare_gbdt as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"learning_rate": 0.1, "max_depth": 6, "pos_weight": 1.0}


def suggest_params(trial):
    """Espacio de búsqueda del repositorio oficial de TabR (el que reutiliza TabM),
    más el peso de la clase positiva. Ver docs/decisiones.md."""
    return {
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": suggest_optional_loguniform(trial, "gamma", 0.001, 100.0),
        "reg_lambda": suggest_optional_loguniform(trial, "reg_lambda", 0.1, 10.0),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 1.0, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 14),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.0001, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed):
    """Entrena con train y para cuando el AUC-PR de validación deja de mejorar.

    El modelo guarda la mejor ronda y `predict` la usa automáticamente.
    """
    params = dict(params)  # copia: no se modifica el diccionario recibido
    pos_weight = params.pop("pos_weight")
    model = XGBClassifier(
        **params,
        n_estimators=MAX_ROUNDS,
        early_stopping_rounds=PATIENCE,
        eval_metric="aucpr",
        scale_pos_weight=pos_weight,
        tree_method="hist",
        enable_categorical=True,  # categóricas nativas (dtype category)
        n_jobs=-1,
        random_state=seed,
    )
    return model.fit(data["X_train"], data["y_train"], eval_set=[(data["X_val"], data["y_val"])], verbose=False)


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return model.predict_proba(X)[:, 1]

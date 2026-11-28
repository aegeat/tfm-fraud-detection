"""LightGBM (contendiente GBDT)."""
import lightgbm as lgb

from src.models.common import MAX_ROUNDS, PATIENCE, suggest_optional_loguniform, suggest_pos_weight
from src.preprocessing import prepare_gbdt as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"learning_rate": 0.1, "num_leaves": 31, "pos_weight": 1.0}


def suggest_params(trial):
    """Espacio de búsqueda del repositorio oficial de TabR (el que reutiliza TabM),
    más el peso de la clase positiva. Ver docs/decisiones.md.

    Nombres de scikit-learn: colsample_bytree = feature_fraction,
    subsample = bagging_fraction, reg_lambda = lambda_l2,
    min_child_weight = min_sum_hessian_in_leaf.
    """
    return {
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": suggest_optional_loguniform(trial, "reg_lambda", 0.1, 10.0),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 1.0, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 768),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.0001, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed):
    """Entrena con train y para cuando el AUC-PR de validación deja de mejorar.

    LightGBM detecta solo las columnas `category`. El modelo guarda la mejor
    ronda y `predict` la usa automáticamente.
    """
    params = dict(params)  # copia: no se modifica el diccionario recibido
    pos_weight = params.pop("pos_weight")
    model = lgb.LGBMClassifier(
        **params,
        n_estimators=MAX_ROUNDS,
        metric="average_precision",  # la única métrica que vigila la parada temprana
        scale_pos_weight=pos_weight,
        subsample_freq=1,  # sin esto LightGBM ignora `subsample`
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    return model.fit(
        data["X_train"],
        data["y_train"],
        eval_X=data["X_val"],
        eval_y=data["y_val"],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return model.predict_proba(X)[:, 1]

"""LightGBM (contendiente GBDT)."""
import lightgbm as lgb

from src.models.common import MAX_ROUNDS, PATIENCE
from src.preprocessing import prepare_gbdt as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"learning_rate": 0.1, "num_leaves": 31, "pos_weight": 1.0}


def train(params, data, seed):
    """Entrena con train y para cuando el AUC-PR de validación deja de mejorar.

    LightGBM detecta solo las columnas `category`. El modelo guarda la mejor
    ronda y `predict` la usa automáticamente.
    """
    model = lgb.LGBMClassifier(
        n_estimators=MAX_ROUNDS,
        metric="average_precision",  # la única métrica que vigila la parada temprana
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        scale_pos_weight=params["pos_weight"],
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

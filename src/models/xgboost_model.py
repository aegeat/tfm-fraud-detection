"""XGBoost (contendiente GBDT)."""
from xgboost import XGBClassifier

from src.models.common import MAX_ROUNDS, PATIENCE
from src.preprocessing import prepare_gbdt as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"learning_rate": 0.1, "max_depth": 6, "pos_weight": 1.0}


def train(params, data, seed):
    """Entrena con train y para cuando el AUC-PR de validación deja de mejorar.

    El modelo guarda la mejor ronda y `predict` la usa automáticamente.
    """
    model = XGBClassifier(
        n_estimators=MAX_ROUNDS,
        early_stopping_rounds=PATIENCE,
        eval_metric="aucpr",
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        scale_pos_weight=params["pos_weight"],
        tree_method="hist",
        enable_categorical=True,  # categóricas nativas (dtype category)
        n_jobs=-1,
        random_state=seed,
    )
    return model.fit(data["X_train"], data["y_train"], eval_set=[(data["X_val"], data["y_val"])], verbose=False)


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return model.predict_proba(X)[:, 1]

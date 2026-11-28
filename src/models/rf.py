"""Random Forest (modelo de referencia)."""
from sklearn.ensemble import RandomForestClassifier

from src.models.common import suggest_pos_weight
from src.preprocessing import prepare_rf as prepare  # noqa: F401 (parte de la interfaz)

N_ESTIMATORS = 50  # fijo: más árboles no sobreajustan, solo cuestan tiempo (ver docs/decisiones.md)

DEFAULT_PARAMS = {"min_samples_leaf": 20, "max_features": "sqrt", "pos_weight": 1.0}


def suggest_params(trial):
    """Espacio de búsqueda (propio: los artículos de referencia no lo cubren)."""
    return {
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "max_features": trial.suggest_float("max_features", 0.1, 0.6),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed):
    """Entrena con train y devuelve el modelo ajustado.

    Random Forest no tiene parada temprana: sus árboles son independientes y
    añadir más no sobreajusta, solo cuesta tiempo.
    """
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        class_weight={0: 1.0, 1: params["pos_weight"]},
        n_jobs=-1,
        random_state=seed,
    )
    return model.fit(data["X_train"], data["y_train"])


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return model.predict_proba(X)[:, 1]

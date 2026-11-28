"""Random Forest (modelo de referencia)."""
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import prepare_rf as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"n_estimators": 100, "min_samples_leaf": 20, "max_features": "sqrt", "pos_weight": 1.0}


def train(params, data, seed):
    """Entrena con train y devuelve el modelo ajustado.

    Random Forest no tiene parada temprana: sus árboles son independientes y
    añadir más no sobreajusta, solo cuesta tiempo.
    """
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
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

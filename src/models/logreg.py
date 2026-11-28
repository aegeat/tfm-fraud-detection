"""Regresión logística (modelo de referencia)."""
from sklearn.linear_model import LogisticRegression

from src.models.common import suggest_pos_weight
from src.preprocessing import prepare_logreg as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {"C": 1.0, "pos_weight": 1.0}


def suggest_params(trial):
    """Espacio de búsqueda (propio: los artículos de referencia no lo cubren)."""
    return {
        "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed):
    """Entrena con train y devuelve el modelo ajustado.

    `pos_weight` es el peso de la clase positiva: cada fraude cuenta como
    `pos_weight` legítimos en la función de pérdida. `C` es la inversa de la
    fuerza de la regularización L2.
    """
    model = LogisticRegression(
        C=params["C"],
        class_weight={0: 1.0, 1: params["pos_weight"]},
        max_iter=1000,
        random_state=seed,
    )
    return model.fit(data["X_train"], data["y_train"])


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return model.predict_proba(X)[:, 1]

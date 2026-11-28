"""Registro de modelos. Todos los módulos ofrecen la misma interfaz:

    prepare(train, val, test) -> X_train, X_val, X_test, [extras...]
    train(params, data, seed) -> modelo entrenado
    predict(model, X)         -> puntuaciones (probabilidad de fraude)
    suggest_params(trial)     -> hiperparámetros de un intento de Optuna
    DEFAULT_PARAMS            -> hiperparámetros por defecto

Así la búsqueda, la evaluación y el bootstrap tratan igual a los 7 modelos.
"""
from src.models import ft_transformer_model, lightgbm_model, logreg, mlp, rf, tabm_model, xgboost_model
from src.preprocessing import TARGET

MODELS = {
    "logreg": logreg,
    "rf": rf,
    "xgboost": xgboost_model,
    "lightgbm": lightgbm_model,
    "mlp": mlp,
    "tabm": tabm_model,
    "ft_transformer": ft_transformer_model,
}


def prepare_data(model_name, train, val, test):
    """Aplica el preprocesado del modelo una sola vez y lo reúne en un diccionario.

    Se llama una vez por modelo; todos los intentos de la búsqueda reutilizan el
    resultado. `extra` guarda lo que devuelva de más el preprocesado de cada
    familia (p. ej. las cardinalidades de las categóricas en las redes).
    """
    X_train, X_val, X_test, *extra = MODELS[model_name].prepare(train, val, test)
    return {
        "X_train": X_train, "y_train": train[TARGET].to_numpy(),
        "X_val": X_val, "y_val": val[TARGET].to_numpy(),
        "X_test": X_test, "y_test": test[TARGET].to_numpy(),
        "extra": extra,
    }

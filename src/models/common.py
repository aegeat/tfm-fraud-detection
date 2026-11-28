"""Constantes compartidas por los modelos con parada temprana (ver docs/decisiones.md)."""

MAX_ROUNDS = 3000  # máximo de árboles (los autores de TabR/TabM usan 4000)
PATIENCE = 100  # rondas sin mejorar el AUC-PR de validación antes de parar (los autores usan 200)

# Rango del peso de la clase positiva, común a todos los modelos. En train hay
# unos 99 legítimos por fraude: 1 = sin ponderar, 100 = clases equilibradas.
POS_WEIGHT_RANGE = (1.0, 100.0)


def suggest_pos_weight(trial):
    """Peso de la clase positiva, en escala logarítmica."""
    return trial.suggest_float("pos_weight", *POS_WEIGHT_RANGE, log=True)


def suggest_optional_loguniform(trial, name, low, high):
    """Devuelve 0 o un valor log-uniforme en [low, high].

    Replica la distribución "?loguniform" de los autores de TabR/TabM: Optuna
    decide primero si el hiperparámetro se usa y, solo si se usa, elige su valor.
    """
    if trial.suggest_categorical(f"use_{name}", [False, True]):
        return trial.suggest_float(name, low, high, log=True)
    return 0.0


def suggest_optional_uniform(trial, name, low, high):
    """Devuelve 0 o un valor uniforme en [low, high] (distribución "?uniform" de
    los autores de TabM; p. ej. dropout: sin dropout, o un valor entre 0 y 0,5)."""
    if trial.suggest_categorical(f"use_{name}", [False, True]):
        return trial.suggest_float(name, low, high)
    return 0.0

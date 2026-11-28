"""Tests de la interfaz común de los modelos (src/models)."""
import numpy as np
import optuna
import pandas as pd
import pytest

from src.models import MODELS, prepare_data
from src.search import run_search
from src.preprocessing import BINARY_COLUMNS, CATEGORICAL_COLUMNS, MISSING_COLUMNS, TARGET


def make_frame(n, seed):
    """DataFrame sintético con las columnas que usa el preprocesado."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"month": 0, "device_fraud_count": 0, "income": rng.normal(size=n)})
    for col in MISSING_COLUMNS:
        df[col] = rng.normal(size=n)
    df.loc[0, MISSING_COLUMNS[0]] = np.nan
    for col in BINARY_COLUMNS:
        df[col] = rng.integers(0, 2, n)
    for col in CATEGORICAL_COLUMNS:
        df[col] = rng.choice(["A", "B", "C"], n)
    df[TARGET] = (df["income"] + rng.normal(size=n) > 1).astype(int)  # depende de income
    return df


@pytest.mark.parametrize("name", MODELS)
def test_model_follows_common_interface(name):
    module = MODELS[name]
    for attr in ("prepare", "train", "predict", "DEFAULT_PARAMS"):
        assert hasattr(module, attr), f"{name} no tiene {attr}"

    data = prepare_data(name, make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    model = module.train(module.DEFAULT_PARAMS, data, seed=0)
    scores = module.predict(model, data["X_val"])

    assert scores.shape == (100,)
    assert np.all((scores >= 0) & (scores <= 1))
    # el modelo aprende algo: puntúa más alto a los fraudes que a los legítimos
    assert scores[data["y_val"] == 1].mean() > scores[data["y_val"] == 0].mean()


@pytest.mark.parametrize("name", MODELS)
def test_search_runs_and_resumes(name, tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data(name, make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    storage = f"sqlite:///{(tmp_path / 'study').as_posix()}.db"

    study = run_search(name, data, n_trials=2, seed=0, storage=storage)
    assert len(study.trials) == 2
    trial = study.best_trial
    assert 0 <= trial.value <= 1
    assert trial.user_attrs["train_seconds"] > 0
    assert "pos_weight" in trial.user_attrs["params"]
    # ningún indicador auxiliar ("use_...") se cuela en los hiperparámetros del modelo
    assert not any(key.startswith("use_") for key in trial.user_attrs["params"])

    # al relanzar con el mismo almacenamiento continúa: solo añade el intento que falta
    study = run_search(name, data, n_trials=3, seed=0, storage=storage)
    assert len(study.trials) == 3

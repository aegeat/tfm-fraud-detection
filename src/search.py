"""Búsqueda de hiperparámetros con Optuna (TPE). Uso:

    python -m src.search --config configs/local.yaml --model xgboost --n-trials 20

Criterio: recall al 5 % de FPR en validación. Cada estudio (modelo y semilla) se
guarda en su propio archivo SQLite (results/optuna/<modelo>_seed<semilla>.db); si ya
existe, la búsqueda continúa donde se quedó.
"""
import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import optuna
import torch

from src.config import load_config, resolve_path
from src.data import load_data, missing_to_nan, split_by_month
from src.metrics import auc_pr, recall_at_threshold, threshold_at_fpr
from src.models import MODELS, prepare_data

# Intentos aleatorios antes de que TPE empiece a guiar la búsqueda: 20, como en
# todos los repositorios de referencia (TabM, MLP y GBDT de TabR)
N_STARTUP_TRIALS = 20


def cpu_model():
    """Modelo de la CPU. En Linux se lee de /proc/cpuinfo, porque
    `platform.processor()` suele devolver solo la arquitectura ("x86_64")."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass  # Windows u otro sistema sin /proc/cpuinfo
    return platform.processor() or None


def environment_info():
    """Versiones y hardware con los que se ejecuta cada intento (reproducibilidad).

    Se guarda en cada intento, porque una búsqueda puede continuar en otra sesión
    o en otra máquina (con la misma GPU, la CPU puede cambiar entre máquinas).
    """
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "platform": platform.platform(),  # sistema operativo (no el nombre del equipo)
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
    }


def study_path(study_dir, model_name, seed, sample_frac=1.0):
    """Archivo SQLite de un estudio: uno por modelo y semilla, para que un archivo
    dañado no se lleve por delante las demás semillas. Las pruebas con submuestra
    van a otro archivo, para no mezclarse con la búsqueda real."""
    name = f"{model_name}_seed{seed}"
    if sample_frac != 1.0:
        name += f"_frac{sample_frac}"
    return Path(study_dir) / f"{name}.db"


def run_search(model_name, data, n_trials, seed, storage=None):
    """Ejecuta (o continúa) la búsqueda de un modelo hasta sumar `n_trials` intentos.

    En cada intento guarda, además del recall, los hiperparámetros limpios, el
    AUC-PR de validación y los segundos de entrenamiento.
    """
    module = MODELS[model_name]

    def objective(trial):
        params = module.suggest_params(trial)
        start = time.perf_counter()
        model = module.train(params, data, seed)
        trial.set_user_attr("train_seconds", time.perf_counter() - start)
        trial.set_user_attr("environment", environment_info())

        scores = module.predict(model, data["X_val"])
        threshold = threshold_at_fpr(data["y_val"], scores)
        trial.set_user_attr("params", params)
        trial.set_user_attr("auc_pr", auc_pr(data["y_val"], scores))
        return recall_at_threshold(data["y_val"], scores, threshold)

    study = optuna.create_study(
        study_name=f"{model_name}_seed{seed}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=N_STARTUP_TRIALS, seed=seed),
        storage=storage,
        load_if_exists=True,
    )
    # Al reanudar, un muestreador con la misma semilla repetiría los mismos
    # hiperparámetros desde el principio. Se siembra con (semilla, intentos ya
    # hechos): sigue siendo reproducible y no repite los intentos anteriores.
    n_existing = len(study.trials)
    if n_existing > 0:
        resume_seed = int(np.random.SeedSequence([seed, n_existing]).generate_state(1)[0])
        study.sampler = optuna.samplers.TPESampler(n_startup_trials=N_STARTUP_TRIALS, seed=resume_seed)
    # Solo cuentan los intentos completados: uno fallido (p. ej. sin memoria en la
    # GPU) se repite al relanzar la búsqueda
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    remaining = n_trials - len(completed)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--n-trials", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sample-frac", type=float, default=1.0, help="Fracción de train que se usa (pruebas rápidas en local)"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    train, val, test = split_by_month(missing_to_nan(load_data(config)))
    if args.sample_frac < 1.0:
        train = train.sample(frac=args.sample_frac, random_state=args.seed)
    data = prepare_data(args.model, train, val, test)

    study_dir = resolve_path(config["results_dir"]) / "optuna"
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_path(study_dir, args.model, args.seed, args.sample_frac).as_posix()}"
    study = run_search(args.model, data, args.n_trials, args.seed, storage=storage)

    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    seconds = [t.user_attrs["train_seconds"] for t in completed]
    print(f"{args.model} · {len(completed)} intentos · mejor recall al 5 % de FPR: {study.best_value:.4f}")
    print(f"  tiempo medio por intento: {sum(seconds) / len(seconds):.1f} s")
    print(f"  mejores hiperparámetros: {study.best_trial.user_attrs['params']}")

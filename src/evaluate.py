"""Evaluación final: entrena las configuraciones elegidas y guarda sus predicciones. Uso:

    python -m src.evaluate --config configs/local.yaml --model xgboost

Para cada modelo, las 3 configuraciones finales (el mejor intento de cada búsqueda,
semillas 0, 1 y 2) se entrenan con 5 semillas nuevas (100-104). Ver docs/decisiones.md.

Cada entrenamiento guarda, en `results_dir/final/`:
- `predictions/<run>.npz`: puntuaciones en validación y en test;
- `models/<run>.pt` (redes) o `models/<run>.joblib` (resto): el modelo entrenado;
- `runs/<run>.json`: hiperparámetros, tiempos, energía (CodeCarbon) y entorno.

Aquí no se calcula ninguna métrica: la elección por validación, las métricas en test
y el bootstrap se hacen después, a partir de las predicciones guardadas. Es
reanudable: un entrenamiento cuyo JSON ya existe no se repite (el JSON se escribe al
final, así que solo existe si todo lo demás se guardó).
"""
import argparse
import json
import time

import joblib
import numpy as np
import optuna
import torch
from codecarbon import OfflineEmissionsTracker

from src.config import load_config, resolve_path
from src.data import load_data, missing_to_nan, split_by_month
from src.models import MODELS, prepare_data
from src.search import environment_info, study_path

SEARCH_SEEDS = (0, 1, 2)  # una configuración final por búsqueda
FINAL_SEEDS = (100, 101, 102, 103, 104)  # no usadas en la búsqueda (maldición del ganador)


def final_configs(study_dir, model_name, search_seeds=SEARCH_SEEDS):
    """Mejor intento de cada búsqueda: {semilla de búsqueda: (hiperparámetros, intento)}."""
    configs = {}
    for search_seed in search_seeds:
        path = study_path(study_dir, model_name, search_seed)
        study = optuna.load_study(study_name=path.stem, storage=f"sqlite:///{path.as_posix()}")
        configs[search_seed] = (study.best_trial.user_attrs["params"], study.best_trial.number)
    return configs


def run_name(model_name, search_seed, seed):
    return f"{model_name}_cfg{search_seed}_seed{seed}"


def save_model(model, path_without_suffix):
    """Guarda el modelo en el formato de su librería y devuelve la ruta.

    Redes: el módulo completo con `torch.save` (para cargarlo en CPU:
    `torch.load(ruta, map_location="cpu", weights_only=False)`). Resto (scikit-learn
    y los envoltorios de XGBoost y LightGBM): `joblib`, la vía que recomienda
    scikit-learn. Cargar un modelo exige las mismas versiones de las librerías.
    """
    if isinstance(model, torch.nn.Module):
        path = path_without_suffix.with_suffix(".pt")
        torch.save(model, path)
    else:
        path = path_without_suffix.with_suffix(".joblib")
        joblib.dump(model, path)
    return path


def train_and_predict(module, params, data, seed, country_iso_code):
    """Entrena midiendo tiempo y energía, y puntúa validación y test.

    CodeCarbon mide solo el entrenamiento. La predicción en test se cronometra
    aparte, como coste de inferencia.
    """
    tracker = OfflineEmissionsTracker(
        country_iso_code=country_iso_code,
        output_methods=[],  # nada a disco ni a internet: los datos se leen del objeto
        measure_power_secs=5,
        log_level="error",
        allow_multiple_runs=True,
    )
    tracker.start()
    start = time.perf_counter()
    model = module.train(params, data, seed)
    train_seconds = time.perf_counter() - start
    tracker.stop()
    energy = tracker.final_emissions_data

    scores_val = module.predict(model, data["X_val"])
    start = time.perf_counter()
    scores_test = module.predict(model, data["X_test"])
    predict_test_seconds = time.perf_counter() - start

    info = {
        "train_seconds": train_seconds,
        "predict_test_seconds": predict_test_seconds,
        # kWh por componente; la CPU y la GPU se miden, la RAM se estima (docs/fuentes.md)
        "energy_kwh": {
            "total": energy.energy_consumed,
            "cpu": energy.cpu_energy,
            "gpu": energy.gpu_energy,
            "ram": energy.ram_energy,
        },
        "codecarbon_cpu_mode": next((h._mode for h in tracker._hardware if type(h).__name__ == "CPU"), None),
        "best_epoch": getattr(model, "best_epoch", None),  # solo redes
    }
    return model, scores_val, scores_test, info


def evaluate_model(model_name, data, study_dir, out_dir, country_iso_code, seeds=FINAL_SEEDS):
    """Ejecuta (o continúa) la evaluación final de un modelo. Devuelve los JSON escritos."""
    module = MODELS[model_name]
    for sub in ("predictions", "models", "runs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    written = []
    for search_seed, (params, trial_number) in final_configs(study_dir, model_name).items():
        for seed in seeds:
            name = run_name(model_name, search_seed, seed)
            json_path = out_dir / "runs" / f"{name}.json"
            if json_path.exists():
                continue  # ya hecho en una ejecución anterior

            model, scores_val, scores_test, info = train_and_predict(module, params, data, seed, country_iso_code)
            np.savez_compressed(out_dir / "predictions" / f"{name}.npz", val=scores_val, test=scores_test)
            model_path = save_model(model, out_dir / "models" / name)

            record = {
                "model": model_name,
                "search_seed": search_seed,
                "search_trial": trial_number,
                "seed": seed,
                "params": params,
                "model_file": model_path.name,
                **info,
                "environment": environment_info(),
            }
            json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            written.append(json_path)
            print(f"{name}: {info['train_seconds']:.1f} s · {info['energy_kwh']['total'] * 1000:.2f} Wh", flush=True)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args()

    config = load_config(args.config)
    train, val, test = split_by_month(missing_to_nan(load_data(config)))
    data = prepare_data(args.model, train, val, test)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    results_dir = resolve_path(config["results_dir"])
    evaluate_model(
        args.model, data, results_dir / "optuna", results_dir / "final", config["country_iso_code"]
    )

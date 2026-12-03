"""Análisis final: métricas, elección por validación y bootstrap pareado. Uso:

    python -m src.analyze --config configs/local.yaml

Lee lo que guarda `src/evaluate.py` en `results_dir/final/` (un JSON y un .npz por
entrenamiento) y escribe ahí mismo tres resúmenes, que sí van al repositorio:
- `runs_metrics.csv`: una fila por entrenamiento (modelo, configuración, semilla);
- `configs_summary.csv`: media y desviación típica de las 5 semillas por
  configuración, y cuál se elige por validación;
- `contrast.json`: el contraste de la hipótesis (mejor DL frente a mejor GBDT).

El test solo se usa aquí, y la elección se hace antes, solo con validación
(ver docs/decisiones.md, 2026-12-02).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data import load_data, split_by_month
from src.metrics import (
    auc_pr, brier, calibrate, fit_calibrator, fpr_at_threshold, fpr_ratio,
    recall_at_threshold, threshold_at_fpr,
)
from src.preprocessing import TARGET

# Familias del contraste: de cada una entra el modelo con mejor recall en validación
FAMILIES = {"gbdt": ("xgboost", "lightgbm"), "dl": ("ft_transformer", "tabm")}
N_SEEDS = 5  # semillas de entrenamiento por configuración (src/evaluate.py)
N_BOOTSTRAP = 10_000  # remuestreos del bootstrap (ver docs/decisiones.md, 2026-12-03)
BOOTSTRAP_SEED = 0
AGE_CUTOFF = 50  # grupos de edad: >= 50 y < 50 (ver docs/datos.md)

# Columnas de métricas que se resumen por configuración
METRICS = [
    "val_recall", "test_recall", "test_recall_own_threshold", "test_fpr",
    "test_auc_pr", "test_brier", "test_fpr_ratio_age",
    "train_seconds", "predict_test_seconds",
    "energy_kwh_total", "energy_kwh_cpu", "energy_kwh_gpu", "energy_kwh_ram",
]


def load_runs(final_dir):
    """Lee los JSON de `final_dir/runs` y las puntuaciones de cada entrenamiento.

    Devuelve un DataFrame (una fila por entrenamiento) y un diccionario
    {nombre del entrenamiento: (puntuaciones de validación, de test)}.
    """
    records, scores = [], {}
    for path in sorted(Path(final_dir, "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        npz = np.load(Path(final_dir, "predictions", f"{path.stem}.npz"))
        scores[path.stem] = (npz["val"], npz["test"])
        records.append({
            "run": path.stem,
            "model": record["model"],
            "search_seed": record["search_seed"],
            "seed": record["seed"],
            "train_seconds": record["train_seconds"],
            "predict_test_seconds": record["predict_test_seconds"],
            **{f"energy_kwh_{k}": v for k, v in record["energy_kwh"].items()},
        })
    return pd.DataFrame(records), scores


def run_metrics(scores_val, scores_test, y_val, y_test, old_test):
    """Métricas de un entrenamiento. El umbral y la calibración salen de validación
    y se aplican tal cual al test."""
    threshold = threshold_at_fpr(y_val, scores_val)
    calibrator = fit_calibrator(y_val, scores_val)
    return {
        "threshold": threshold,
        "val_recall": recall_at_threshold(y_val, scores_val, threshold),
        "test_recall": recall_at_threshold(y_test, scores_test, threshold),
        "test_fpr": fpr_at_threshold(y_test, scores_test, threshold),
        # referencia para comparar con el paper de BAF: umbral fijado en el propio test
        "test_recall_own_threshold": recall_at_threshold(
            y_test, scores_test, threshold_at_fpr(y_test, scores_test)
        ),
        "test_auc_pr": auc_pr(y_test, scores_test),
        "test_brier": brier(y_test, calibrate(calibrator, scores_test)),
        "test_fpr_ratio_age": fpr_ratio(y_test, scores_test, threshold, old_test),
    }


def summarize_configs(runs):
    """Media y desviación típica de las semillas de cada configuración, y la elegida
    de cada modelo: la de mayor recall medio en validación."""
    grouped = runs.groupby(["model", "search_seed"])
    summary = grouped[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_seeds", grouped.size())
    summary = summary.reset_index()
    best = summary.groupby("model")["val_recall_mean"].idxmax()
    summary["selected"] = summary.index.isin(best)
    return summary


def select_contenders(summary):
    """Modelo y configuración de cada familia, elegidos solo por validación."""
    selected = summary[summary["selected"]].set_index("model")
    contenders = {}
    for family, models in FAMILIES.items():
        model = selected.loc[list(models), "val_recall_mean"].idxmax()
        contenders[family] = (model, int(selected.loc[model, "search_seed"]))
    return contenders


def bootstrap_difference(hits_a, hits_b, n_rows, positive_idx, n_resamples, seed):
    """Bootstrap pareado de la diferencia de recall medio (A - B) en test.

    `hits_a` y `hits_b`: matrices (fraudes del test × semillas) con 1 si esa
    versión del modelo detecta el fraude con su umbral de validación. En cada
    remuestreo se sortean `n_rows` filas del test con reemplazo (las mismas para
    los dos modelos); el recall de cada semilla es la fracción de fraudes
    sorteados que detecta, y se promedian las semillas. Solo los fraudes afectan
    al recall, pero se sortean todas las filas, así que el número de fraudes de
    cada remuestreo varía como en una muestra real.
    """
    rng = np.random.default_rng(seed)
    diff_hits = hits_a.mean(axis=1) - hits_b.mean(axis=1)  # media de semillas, por fraude
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        counts = np.bincount(rng.integers(0, n_rows, n_rows), minlength=n_rows)[positive_idx]
        diffs[i] = counts @ diff_hits / counts.sum()
    return diffs


def contrast(runs, scores, contenders, y_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Contraste de la hipótesis: recall medio (5 semillas) del mejor DL menos el
    del mejor GBDT, con IC 95 % por bootstrap pareado (percentiles)."""
    positive_idx = np.flatnonzero(y_test == 1)
    hits = {}
    for family, (model, search_seed) in contenders.items():
        rows = runs[(runs["model"] == model) & (runs["search_seed"] == search_seed)]
        assert len(rows) == N_SEEDS, f"{model} cfg{search_seed}: {len(rows)} semillas, se esperaban {N_SEEDS}"
        hits[family] = np.column_stack([
            scores[r.run][1][positive_idx] >= r.threshold for r in rows.itertuples()
        ]).astype(float)

    diffs = bootstrap_difference(hits["dl"], hits["gbdt"], len(y_test), positive_idx, n_resamples, seed)
    observed = hits["dl"].mean() - hits["gbdt"].mean()
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "dl": {"model": contenders["dl"][0], "search_seed": contenders["dl"][1],
               "test_recall_mean": hits["dl"].mean()},
        "gbdt": {"model": contenders["gbdt"][0], "search_seed": contenders["gbdt"][1],
                 "test_recall_mean": hits["gbdt"].mean()},
        "difference": observed,
        "ci95": [low, high],
        "hypothesis_confirmed": bool(low > 0),
        "n_resamples": n_resamples,
        "bootstrap_seed": seed,
    }


def analyze(final_dir, y_val, y_test, old_test):
    """Calcula y guarda los tres resúmenes. Devuelve el contraste (o None si aún
    faltan entrenamientos de los modelos que compiten)."""
    runs, scores = load_runs(final_dir)
    metrics = [run_metrics(*scores[name], y_val, y_test, old_test) for name in runs["run"]]
    runs = pd.concat([runs, pd.DataFrame(metrics)], axis=1)
    runs.sort_values(["model", "search_seed", "seed"]).to_csv(Path(final_dir, "runs_metrics.csv"), index=False)

    summary = summarize_configs(runs)
    summary.to_csv(Path(final_dir, "configs_summary.csv"), index=False)

    contenders_done = all(
        (runs["model"] == m).sum() == 3 * N_SEEDS for models in FAMILIES.values() for m in models
    )
    if not contenders_done:
        print("Faltan entrenamientos de XGBoost, LightGBM, TabM o FT-Transformer: sin contraste.")
        return None
    result = contrast(runs, scores, select_contenders(summary), y_test)
    Path(final_dir, "contrast.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    _, val, test = split_by_month(load_data(config))
    result = analyze(
        resolve_path(config["results_dir"]) / "final",
        val[TARGET].to_numpy(), test[TARGET].to_numpy(),
        (test["customer_age"] >= AGE_CUTOFF).to_numpy(),
    )
    if result is not None:
        print(json.dumps(result, indent=2))

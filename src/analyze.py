"""Análisis final: métricas, elección por validación y bootstrap pareado. Uso:

    python -m src.analyze --config configs/local.yaml

Lee lo que guarda `src/evaluate.py` en `results_dir/final/` (un JSON y un .npz por
entrenamiento) y escribe ahí mismo cuatro resúmenes, que sí van al repositorio:
- `runs_metrics.csv`: una fila por entrenamiento (modelo, configuración, semilla);
- `configs_summary.csv`: media y desviación típica de las 5 semillas por
  configuración, y cuál se elige por validación;
- `operations.csv`: análisis operativo de la configuración elegida de cada modelo
  (alertas por cada 10.000 solicitudes y coste esperado);
- `contrast.json`: el contraste de la hipótesis (mejor DL frente a mejor GBDT) y
  análisis posteriores: sensibilidad (umbral fijado sobre el propio test),
  robustez (IC que incluye también el umbral y las semillas de entrenamiento), IC
  de la diferencia de FPR real en test e IC del cociente de FPR por edad de cada modelo.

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
    TARGET_FPR, auc_pr, brier, calibrate, fit_calibrator, fpr_at_threshold, fpr_ratio,
    log_loss, recall_at_threshold, threshold_at_fpr,
)
from src.preprocessing import TARGET

# Familias del contraste: de cada una entra el modelo con mejor recall en validación
FAMILIES = {"gbdt": ("xgboost", "lightgbm"), "dl": ("ft_transformer", "tabm")}
N_SEEDS = 5  # semillas de entrenamiento por configuración (src/evaluate.py)
N_BOOTSTRAP = 10_000  # remuestreos del bootstrap (ver docs/decisiones.md, 2026-12-03)
BOOTSTRAP_SEED = 0
AGE_CUTOFF = 50  # grupos de edad: >= 50 y < 50 (ver docs/datos.md)
# Análisis operativo (ver docs/decisiones.md, 2026-12-11): cifras por cada 10.000
# solicitudes y cocientes entre el coste de un fraude no detectado y el de una falsa alarma
PER_APPLICATIONS = 10_000
COST_RATIOS = (10, 25, 50, 100)

# Columnas de métricas que se resumen por configuración
METRICS = [
    "val_recall", "val_fpr", "val_alert_rate", "test_alert_rate",
    "test_recall", "test_recall_own_threshold", "test_fpr",
    "test_auc_pr", "test_brier", "test_log_loss", "test_log_loss_raw", "test_fpr_ratio_age",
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
        "val_fpr": fpr_at_threshold(y_val, scores_val, threshold),
        # fracción de solicitudes que generan alerta (fraudes y legítimos)
        "val_alert_rate": np.mean(scores_val >= threshold),
        "test_alert_rate": np.mean(scores_test >= threshold),
        "test_recall": recall_at_threshold(y_test, scores_test, threshold),
        "test_fpr": fpr_at_threshold(y_test, scores_test, threshold),
        # referencia para comparar con el paper de BAF: umbral fijado en el propio test
        "test_recall_own_threshold": recall_at_threshold(
            y_test, scores_test, threshold_at_fpr(y_test, scores_test)
        ),
        "test_auc_pr": auc_pr(y_test, scores_test),
        # Calibración (ver docs/decisiones.md, 2026-12-20): tras Platt (ajustado en
        # validación) mide lo bien que se calibran las puntuaciones con una
        # recalibración común; la log-loss sin Platt muestra la salida directa del
        # modelo, deformada por su peso de la clase positiva
        "test_brier": brier(y_test, calibrate(calibrator, scores_test)),
        "test_log_loss": log_loss(y_test, calibrate(calibrator, scores_test)),
        "test_log_loss_raw": log_loss(y_test, scores_test),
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


def operational_summary(summary, y_test, cost_ratios=COST_RATIOS, per=PER_APPLICATIONS):
    """Análisis operativo de la configuración elegida de cada modelo (decidido tras
    ver los resultados, a raíz de la revisión del profesor; ver docs/decisiones.md
    2026-12-11). Todo por cada `per` solicitudes y con el umbral de validación:
    - alertas previstas (tasa de validación) y alertas reales en test;
    - aumento de los falsos positivos sobre lo previsto (FPR test / FPR validación - 1);
    - fraudes detectados y no detectados en test;
    - coste esperado con distintos cocientes r = coste de un fraude no detectado /
      coste de revisar una falsa alarma, en unidades de una falsa alarma:
      coste = falsos positivos + r × fraudes no detectados.
    Las medias de las 5 semillas son exactas, porque todo es lineal en las tasas.
    """
    prevalence = np.mean(y_test)
    s = summary[summary["selected"]].set_index("model")
    fp = s["test_fpr_mean"] * (1 - prevalence) * per
    missed = (1 - s["test_recall_mean"]) * prevalence * per
    table = pd.DataFrame({
        "search_seed": s["search_seed"],
        "alerts_planned": s["val_alert_rate_mean"] * per,
        "alerts_test": s["test_alert_rate_mean"] * per,
        "false_positives_test": fp,
        "false_positive_increase": s["test_fpr_mean"] / s["val_fpr_mean"] - 1,
        "frauds_detected_test": s["test_recall_mean"] * prevalence * per,
        "frauds_missed_test": missed,
    })
    for r in cost_ratios:
        table[f"cost_r{r}"] = fp + r * missed
    return table.sort_values("cost_r" + str(cost_ratios[0])).reset_index()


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
    versión del modelo detecta el fraude con su umbral de validación. Sirve igual
    para la FPR: legítimos en lugar de fraudes y 1 si la versión los marca. En cada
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


def fpr_difference(runs, scores, contenders, y_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """IC de la diferencia de FPR real en test (A - B) con el umbral de validación
    (decidido tras ver los resultados, a raíz de la revisión del profesor; ver
    docs/decisiones.md 2026-12-20). Es el mismo bootstrap que el del recall
    (`bootstrap_difference`), aplicado a los legítimos en lugar de a los fraudes, y
    con la misma semilla: los remuestreos del test son los mismos que en el contraste."""
    legit_idx = np.flatnonzero(y_test == 0)
    flags = {}
    for family, rows in contender_runs(runs, contenders).items():
        flags[family] = np.column_stack([
            scores[r.run][1][legit_idx] >= r.threshold for r in rows.itertuples()
        ]).astype(float)
    diffs = bootstrap_difference(flags["dl"], flags["gbdt"], len(y_test), legit_idx, n_resamples, seed)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "dl_test_fpr_mean": float(flags["dl"].mean()),
        "gbdt_test_fpr_mean": float(flags["gbdt"].mean()),
        "difference": float(flags["dl"].mean() - flags["gbdt"].mean()),
        "ci95": [low, high],
    }


def bootstrap_fpr_ratio(flags_a, flags_b, n_rows, idx_a, idx_b, n_resamples, seed):
    """Bootstrap del cociente de FPR entre dos grupos (menor / mayor), promediado
    entre las versiones (semillas) de cada modelo.

    `flags_a`, `flags_b`: matrices (legítimos del grupo × versiones) con 1 si esa
    versión marca al legítimo como fraude; `idx_a`, `idx_b`: posición de esos
    legítimos en el test. Las columnas pueden ser de varios modelos a la vez: se
    devuelve el cociente de cada columna en cada remuestreo (remuestreos × columnas),
    y quien llama promedia las semillas de cada modelo. Se sortean todas las filas
    del test, como en el contraste.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((n_resamples, flags_a.shape[1]))
    for i in range(n_resamples):
        counts = np.bincount(rng.integers(0, n_rows, n_rows), minlength=n_rows)
        ca, cb = counts[idx_a], counts[idx_b]
        fpr_a, fpr_b = ca @ flags_a / ca.sum(), cb @ flags_b / cb.sum()
        out[i] = np.minimum(fpr_a, fpr_b) / np.maximum(fpr_a, fpr_b)
    return out


def fpr_ratio_intervals(runs, scores, summary, y_test, old_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """IC 95 % del cociente de FPR por edad de la configuración elegida de cada modelo
    (media de sus 5 semillas, como en `configs_summary.csv`). Decidido tras ver los
    resultados, a raíz de la revisión del profesor (ver docs/decisiones.md 2026-12-20)."""
    old_idx = np.flatnonzero((y_test == 0) & old_test)
    young_idx = np.flatnonzero((y_test == 0) & ~old_test)
    selected = summary[summary["selected"]]
    columns, owners, observed = {"old": [], "young": []}, [], {}
    for model, search_seed in zip(selected["model"], selected["search_seed"]):
        rows = runs[(runs["model"] == model) & (runs["search_seed"] == search_seed)]
        observed[model] = rows["test_fpr_ratio_age"].mean()
        for r in rows.itertuples():
            test = scores[r.run][1]
            columns["old"].append(test[old_idx] >= r.threshold)
            columns["young"].append(test[young_idx] >= r.threshold)
            owners.append(model)
    ratios = bootstrap_fpr_ratio(
        np.column_stack(columns["old"]).astype(float), np.column_stack(columns["young"]).astype(float),
        len(y_test), old_idx, young_idx, n_resamples, seed,
    )
    owners = np.array(owners)
    result = {}
    for model in selected["model"]:
        low, high = np.percentile(ratios[:, owners == model].mean(axis=1), [2.5, 97.5])
        result[model] = {"fpr_ratio_age_mean": float(observed[model]), "ci95": [low, high]}
    return result


def contender_runs(runs, contenders):
    """{familia: filas de `runs` con las 5 semillas de su configuración elegida}."""
    selected = {}
    for family, (model, search_seed) in contenders.items():
        rows = runs[(runs["model"] == model) & (runs["search_seed"] == search_seed)]
        assert len(rows) == N_SEEDS, f"{model} cfg{search_seed}: {len(rows)} semillas, se esperaban {N_SEEDS}"
        selected[family] = rows
    return selected


def recall_own_threshold_weighted(legit_desc, legit_w, pos_asc, pos_w, target_fpr=TARGET_FPR):
    """Recall con el umbral fijado sobre la propia muestra, con pesos por fila
    (cuántas veces sale cada fila en un remuestreo).

    Equivale a `threshold_at_fpr` + `recall_at_threshold` sobre la muestra
    expandida: el FPR solo cambia en las puntuaciones de los legítimos, así que se
    busca la primera puntuación legítima (de mayor a menor) con la que el FPR
    llegaría al 5 %; el umbral elegido queda justo por encima de ella, y se
    detectan los fraudes con puntuación estrictamente mayor.
    `legit_desc`: puntuaciones de los legítimos, de mayor a menor; `pos_asc`: las
    de los fraudes, de menor a mayor; `legit_w` y `pos_w`, sus pesos en ese orden.
    """
    level = fpr_level_weighted(legit_desc, legit_w, target_fpr)
    first_detected = np.searchsorted(pos_asc, level, side="right")
    return pos_w[first_detected:].sum() / pos_w.sum()


def fpr_level_weighted(legit_desc, legit_w, target_fpr=TARGET_FPR):
    """Primera puntuación legítima (de mayor a menor) con la que el FPR, contando
    cada legítimo tantas veces como su peso, llegaría a `target_fpr`. El umbral de
    `threshold_at_fpr` queda justo por encima de ella."""
    cum = np.cumsum(legit_w)
    return legit_desc[np.searchsorted(cum, target_fpr * cum[-1], side="left")]


def threshold_at_fpr_weighted(legit_desc, legit_w, all_asc, all_w, target_fpr=TARGET_FPR):
    """Mismo umbral que `threshold_at_fpr` sobre la muestra expandida (cada fila
    repetida tantas veces como su peso): la menor puntuación de la muestra, de
    cualquier clase, estrictamente mayor que el nivel del 5 % de FPR.
    `all_asc`: todas las puntuaciones de menor a mayor; `all_w`: sus pesos."""
    level = fpr_level_weighted(legit_desc, legit_w, target_fpr)
    start = np.searchsorted(all_asc, level, side="right")
    present = np.flatnonzero(all_w[start:])  # solo cuentan las filas que salen en la muestra
    return all_asc[start + present[0]] if len(present) else np.inf


def bootstrap_difference_own_threshold(scores_a, scores_b, y, n_resamples, seed):
    """Bootstrap pareado de la diferencia de recall medio (A - B) cuando el umbral
    se fija sobre el propio test. A diferencia de `bootstrap_difference`, el
    umbral se recalcula en cada remuestreo, porque depende de la muestra.
    `scores_a` y `scores_b`: listas con las puntuaciones de test de cada semilla.
    Con la misma semilla, los remuestreos son los mismos que en el contraste principal.
    """
    legit_idx, positive_idx = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    # Por cada semilla: índices de legítimos (puntuación descendente) y de fraudes (ascendente)
    prepared = []
    for scores in (*scores_a, *scores_b):
        legit_order = legit_idx[np.argsort(-scores[legit_idx], kind="stable")]
        pos_order = positive_idx[np.argsort(scores[positive_idx], kind="stable")]
        prepared.append((scores[legit_order], legit_order, scores[pos_order], pos_order))

    def mean_recalls(counts):
        recalls = [recall_own_threshold_weighted(ld, counts[lo], pa, counts[po]) for ld, lo, pa, po in prepared]
        return np.mean(recalls[:len(scores_a)]) - np.mean(recalls[len(scores_a):])

    rng = np.random.default_rng(seed)
    n_rows = len(y)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        diffs[i] = mean_recalls(np.bincount(rng.integers(0, n_rows, n_rows), minlength=n_rows))
    observed = mean_recalls(np.ones(n_rows, dtype=np.int64))
    return observed, diffs


def sensitivity_own_threshold(runs, scores, contenders, y_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Análisis de sensibilidad (decidido tras ver los resultados, ver
    docs/decisiones.md 2026-12-05): la misma diferencia, con el umbral fijado
    sobre el propio test, que fuerza un FPR del 5 % en ambos modelos. Separa la
    ventaja en ordenación de la que viene de un FPR real distinto. No cambia el
    veredicto de la hipótesis."""
    rows = contender_runs(runs, contenders)
    test_scores = {family: [scores[r.run][1] for r in rows[family].itertuples()] for family in rows}
    observed, diffs = bootstrap_difference_own_threshold(
        test_scores["dl"], test_scores["gbdt"], y_test, n_resamples, seed
    )
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "dl_test_recall_mean": float(rows["dl"]["test_recall_own_threshold"].mean()),
        "gbdt_test_recall_mean": float(rows["gbdt"]["test_recall_own_threshold"].mean()),
        "difference": float(observed),
        "ci95": [low, high],
    }


def bootstrap_difference_robust(scores_a, scores_b, y_val, y_test, n_resamples, seed):
    """Bootstrap pareado de la diferencia de recall medio (A - B) que, además de las
    filas del test, remuestrea en cada iteración:
    - las filas de validación (las mismas para los dos modelos), y con ellas se
      recalcula el umbral de validación de cada entrenamiento;
    - las semillas de entrenamiento de cada modelo (5 de 5, con reemplazo, por
      separado en A y en B: las semillas de un modelo no se corresponden con las del otro).
    `scores_a` y `scores_b`: listas de pares (puntuaciones de validación, de test), una
    por semilla. Las filas del test se sortean con la misma semilla que el contraste
    principal (mismos remuestreos del test); validación y semillas, con otra.
    """
    val_legit = np.flatnonzero(y_val == 0)
    test_pos = np.flatnonzero(y_test == 1)
    prepared = []
    for val, test in (*scores_a, *scores_b):
        legit_order = val_legit[np.argsort(-val[val_legit], kind="stable")]
        all_order = np.argsort(val, kind="stable")
        pos_order = test_pos[np.argsort(test[test_pos], kind="stable")]
        prepared.append((val[legit_order], legit_order, val[all_order], all_order, test[pos_order], pos_order))

    def recalls(val_counts, test_counts):
        """Recall en test de cada entrenamiento con el umbral de la validación remuestreada."""
        out = np.empty(len(prepared))
        for r, (legit_desc, legit_idx, all_asc, all_idx, pos_asc, pos_idx) in enumerate(prepared):
            threshold = threshold_at_fpr_weighted(legit_desc, val_counts[legit_idx], all_asc, val_counts[all_idx])
            pos_w = test_counts[pos_idx]
            out[r] = pos_w[np.searchsorted(pos_asc, threshold, side="left"):].sum() / pos_w.sum()
        return out

    n_a, n_b = len(scores_a), len(scores_b)
    n_val, n_test = len(y_val), len(y_test)
    rng_test = np.random.default_rng(seed)
    rng_other = np.random.default_rng(seed + 1)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        test_counts = np.bincount(rng_test.integers(0, n_test, n_test), minlength=n_test)
        val_counts = np.bincount(rng_other.integers(0, n_val, n_val), minlength=n_val)
        rec = recalls(val_counts, test_counts)
        seeds_a = rng_other.integers(0, n_a, n_a)
        seeds_b = n_a + rng_other.integers(0, n_b, n_b)
        diffs[i] = rec[seeds_a].mean() - rec[seeds_b].mean()
    rec = recalls(np.ones(n_val, dtype=np.int64), np.ones(n_test, dtype=np.int64))
    observed = rec[:n_a].mean() - rec[n_a:].mean()
    return observed, diffs


def robustness(runs, scores, contenders, y_val, y_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Análisis de robustez (decidido tras ver los resultados, a raíz de la revisión
    del profesor; ver docs/decisiones.md 2026-12-11): el contraste principal con un IC
    que incluye también la incertidumbre del umbral y la de las semillas de
    entrenamiento. La de la búsqueda (solo 3 configuraciones) queda fuera. No cambia
    el veredicto de la hipótesis."""
    rows = contender_runs(runs, contenders)
    pairs = {family: [scores[r.run] for r in rows[family].itertuples()] for family in rows}
    observed, diffs = bootstrap_difference_robust(pairs["dl"], pairs["gbdt"], y_val, y_test, n_resamples, seed)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": float(observed),
        "ci95": [low, high],
        "sources": ["test_rows", "validation_rows_threshold", "training_seeds"],
    }


def contrast(runs, scores, contenders, y_test, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Contraste de la hipótesis: recall medio (5 semillas) del mejor DL menos el
    del mejor GBDT, con IC 95 % por bootstrap pareado (percentiles)."""
    positive_idx = np.flatnonzero(y_test == 1)
    hits = {}
    for family, rows in contender_runs(runs, contenders).items():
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
    operational_summary(summary, y_test).to_csv(Path(final_dir, "operations.csv"), index=False)

    contenders_done = all(
        (runs["model"] == m).sum() == 3 * N_SEEDS for models in FAMILIES.values() for m in models
    )
    if not contenders_done:
        print("Faltan entrenamientos de XGBoost, LightGBM, TabM o FT-Transformer: sin contraste.")
        return None
    contenders = select_contenders(summary)
    result = contrast(runs, scores, contenders, y_test)
    result["sensitivity_own_threshold"] = sensitivity_own_threshold(runs, scores, contenders, y_test)
    result["robustness"] = robustness(runs, scores, contenders, y_val, y_test)
    result["fpr_difference"] = fpr_difference(runs, scores, contenders, y_test)
    result["fpr_ratio_age"] = fpr_ratio_intervals(runs, scores, summary, y_test, old_test)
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

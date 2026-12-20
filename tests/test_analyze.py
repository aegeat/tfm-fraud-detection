"""Tests del análisis final (src/analyze.py) con entrenamientos sintéticos."""
import json

import numpy as np
import pandas as pd
import pytest

from src.analyze import (
    analyze, bootstrap_difference, bootstrap_fpr_ratio, recall_own_threshold_weighted,
    threshold_at_fpr_weighted,
)
from src.metrics import fpr_ratio, recall_at_threshold, threshold_at_fpr

SEEDS = (100, 101, 102, 103, 104)


def make_labels(n, seed):
    return (np.random.default_rng(seed).random(n) < 0.1).astype(int)


def write_run(final_dir, model, search_seed, seed, y_val, y_test, signal):
    """Simula lo que guarda src/evaluate.py: puntuaciones que separan mejor las
    clases cuanto mayor es `signal`."""
    rng = np.random.default_rng(1000 * search_seed + seed)
    name = f"{model}_cfg{search_seed}_seed{seed}"
    val = 1 / (1 + np.exp(-(signal * y_val + rng.normal(size=len(y_val)))))
    test = 1 / (1 + np.exp(-(signal * y_test + rng.normal(size=len(y_test)))))
    np.savez_compressed(final_dir / "predictions" / f"{name}.npz", val=val, test=test)
    record = {
        "model": model, "search_seed": search_seed, "seed": seed,
        "train_seconds": 1.0, "predict_test_seconds": 0.1,
        "energy_kwh": {"total": 0.003, "cpu": 0.001, "gpu": 0.001, "ram": 0.001},
    }
    (final_dir / "runs" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def final_dir(tmp_path):
    for sub in ("runs", "predictions"):
        (tmp_path / sub).mkdir()
    return tmp_path


def test_bootstrap_difference_is_paired():
    hits = np.random.default_rng(0).integers(0, 2, (40, 5)).astype(float)
    positive_idx = np.arange(40)  # 40 fraudes entre 400 filas
    same = bootstrap_difference(hits, hits, 400, positive_idx, 200, seed=0)
    assert np.all(same == 0)  # mismas filas para los dos: diferencia exactamente 0
    all_vs_none = bootstrap_difference(np.ones((40, 5)), np.zeros((40, 5)), 400, positive_idx, 200, seed=0)
    assert np.allclose(all_vs_none, 1)


@pytest.mark.parametrize("seed", range(5))
def test_recall_own_threshold_weighted_matches_metrics(seed):
    """Con pesos, da lo mismo que las funciones de src/metrics.py sobre la muestra
    expandida (cada fila repetida tantas veces como su peso), también con empates."""
    rng = np.random.default_rng(seed)
    y = (rng.random(3000) < 0.1).astype(int)
    scores = np.round(rng.normal(size=3000) + y, 1)  # redondeo: muchos empates
    for weights in (np.ones(3000, dtype=int), rng.integers(0, 3, 3000)):
        legit, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        legit = legit[np.argsort(-scores[legit], kind="stable")]
        pos = pos[np.argsort(scores[pos], kind="stable")]
        got = recall_own_threshold_weighted(scores[legit], weights[legit], scores[pos], weights[pos])

        y_exp, s_exp = np.repeat(y, weights), np.repeat(scores, weights)
        expected = recall_at_threshold(y_exp, s_exp, threshold_at_fpr(y_exp, s_exp))
        assert got == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_threshold_at_fpr_weighted_matches_metrics(seed):
    """El umbral con pesos es exactamente el de `threshold_at_fpr` sobre la muestra
    expandida, también con empates y con filas que no salen (peso 0)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(3000) < 0.1).astype(int)
    scores = np.round(rng.normal(size=3000) + y, 1)
    for weights in (np.ones(3000, dtype=int), rng.integers(0, 3, 3000)):
        legit = np.flatnonzero(y == 0)
        legit = legit[np.argsort(-scores[legit], kind="stable")]
        order = np.argsort(scores, kind="stable")
        got = threshold_at_fpr_weighted(scores[legit], weights[legit], scores[order], weights[order])

        y_exp, s_exp = np.repeat(y, weights), np.repeat(scores, weights)
        assert got == threshold_at_fpr(y_exp, s_exp)


def test_bootstrap_fpr_ratio_without_resampling_matches_metrics():
    """Con un remuestreo que repite cada fila exactamente una vez, el cociente es
    el de `fpr_ratio` sobre los datos originales."""
    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.1).astype(int)
    group = rng.random(n) < 0.3
    scores = rng.normal(size=n) + y + 0.5 * group
    threshold = 1.0
    idx_a, idx_b = np.flatnonzero((y == 0) & group), np.flatnonzero((y == 0) & ~group)
    flags_a = (scores[idx_a] >= threshold).astype(float)[:, None]
    flags_b = (scores[idx_b] >= threshold).astype(float)[:, None]

    class IdentityRng:  # sustituye al generador: devuelve cada fila una vez
        def integers(self, low, high, size):
            return np.arange(size)

    original = np.random.default_rng
    np.random.default_rng = lambda seed: IdentityRng()
    try:
        got = bootstrap_fpr_ratio(flags_a, flags_b, n, idx_a, idx_b, 1, seed=0)
    finally:
        np.random.default_rng = original
    assert got[0, 0] == pytest.approx(fpr_ratio(y, scores, threshold, group))


def test_analyze_selects_by_validation_and_runs_contrast(final_dir):
    y_val, y_test = make_labels(2000, 0), make_labels(2000, 1)
    old_test = np.random.default_rng(2).random(2000) < 0.3
    signals = {"xgboost": 1.5, "lightgbm": 1.0, "tabm": 2.5, "ft_transformer": 2.0}
    for model, signal in signals.items():
        for search_seed in (0, 1, 2):
            boost = 0.5 if search_seed == 1 else 0.0  # la configuración 1 es la mejor
            for seed in SEEDS:
                write_run(final_dir, model, search_seed, seed, y_val, y_test, signal + boost)

    result = analyze(final_dir, y_val, y_test, old_test)

    assert result["dl"]["model"] == "tabm" and result["gbdt"]["model"] == "xgboost"
    assert result["dl"]["search_seed"] == 1 and result["gbdt"]["search_seed"] == 1
    low, high = result["ci95"]
    assert low <= result["difference"] <= high
    assert result["hypothesis_confirmed"] == (low > 0)

    # Sensibilidad: la diferencia observada es la de los recalls con umbral del propio test
    sens = result["sensitivity_own_threshold"]
    assert sens["difference"] == pytest.approx(sens["dl_test_recall_mean"] - sens["gbdt_test_recall_mean"])
    assert sens["ci95"][0] <= sens["difference"] <= sens["ci95"][1]

    # Robustez: sin remuestrear, reproduce exactamente la diferencia del contraste principal
    robust = result["robustness"]
    assert robust["difference"] == pytest.approx(result["difference"])
    assert robust["ci95"][0] <= robust["difference"] <= robust["ci95"][1]
    # Al añadir fuentes de variación, el intervalo no debería estrecharse
    assert robust["ci95"][1] - robust["ci95"][0] >= 0.9 * (high - low)

    runs = pd.read_csv(final_dir / "runs_metrics.csv")
    assert len(runs) == 60

    # Diferencia de FPR: la observada es la de las FPR medias de las dos configuraciones
    fpr = result["fpr_difference"]
    chosen = {fam: runs[(runs["model"] == result[fam]["model"]) & (runs["search_seed"] == result[fam]["search_seed"])]
              for fam in ("dl", "gbdt")}
    assert fpr["dl_test_fpr_mean"] == pytest.approx(chosen["dl"]["test_fpr"].mean())
    assert fpr["difference"] == pytest.approx(chosen["dl"]["test_fpr"].mean() - chosen["gbdt"]["test_fpr"].mean())
    assert fpr["ci95"][0] <= fpr["difference"] <= fpr["ci95"][1]

    # Cociente de FPR por edad: un IC por modelo, alrededor de la media de sus semillas
    assert set(result["fpr_ratio_age"]) == set(signals)
    for model, item in result["fpr_ratio_age"].items():
        assert 0 <= item["ci95"][0] <= item["ci95"][1] <= 1
        assert item["ci95"][0] - 0.02 <= item["fpr_ratio_age_mean"] <= item["ci95"][1] + 0.02

    # Calibración: la log-loss tras Platt es menor que la de la salida directa
    assert (runs["test_log_loss"] > 0).all()
    assert (runs["test_log_loss"] < runs["test_log_loss_raw"]).mean() > 0.9
    assert runs["val_recall"].between(0, 1).all() and runs["test_fpr_ratio_age"].between(0, 1).all()
    summary = pd.read_csv(final_dir / "configs_summary.csv")
    assert (summary["n_seeds"] == 5).all()
    assert summary["selected"].sum() == 4  # una configuración por modelo
    assert json.loads((final_dir / "contrast.json").read_text(encoding="utf-8")) == result

    # Análisis operativo: una fila por modelo; alertas = falsos positivos + fraudes detectados
    ops = pd.read_csv(final_dir / "operations.csv")
    assert len(ops) == 4
    assert np.allclose(ops["alerts_test"], ops["false_positives_test"] + ops["frauds_detected_test"])
    assert np.allclose(ops["cost_r10"], ops["false_positives_test"] + 10 * ops["frauds_missed_test"])
    prevalence_per_10k = y_test.mean() * 10_000
    assert np.allclose(ops["frauds_detected_test"] + ops["frauds_missed_test"], prevalence_per_10k)


def test_analyze_without_all_contenders_has_no_contrast(final_dir):
    y_val, y_test = make_labels(500, 0), make_labels(500, 1)
    for search_seed in (0, 1, 2):
        for seed in SEEDS:
            write_run(final_dir, "logreg", search_seed, seed, y_val, y_test, 1.0)

    assert analyze(final_dir, y_val, y_test, np.zeros(500, bool) | (np.arange(500) < 200)) is None
    assert (final_dir / "configs_summary.csv").exists()
    assert not (final_dir / "contrast.json").exists()

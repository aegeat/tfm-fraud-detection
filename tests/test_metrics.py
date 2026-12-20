"""Tests de src/metrics.py."""
import numpy as np

from src.metrics import (
    auc_pr,
    brier,
    calibrate,
    fit_calibrator,
    fpr_at_threshold,
    fpr_ratio,
    log_loss,
    recall_at_threshold,
    threshold_at_fpr,
)


def test_threshold_fpr_strictly_below_target():
    # 100 legítimos con puntuaciones 0..99 y 10 fraudes con puntuaciones altas
    y = np.r_[np.zeros(100), np.ones(10)]
    scores = np.r_[np.arange(100), np.arange(90, 100) + 0.5]
    t = threshold_at_fpr(y, scores)
    # El mayor FPR < 5 % es 4 % (legítimos 96..99). Lo dan los umbrales 96 y 95.5
    # (un fraude); se toma el menor, 95.5, que añade ese fraude sin subir el FPR
    assert t == 95.5
    assert fpr_at_threshold(y, scores, t) == 0.04
    assert recall_at_threshold(y, scores, t) == 0.5  # fraudes 95.5..99.5


def test_threshold_never_reaches_target_exactly():
    # Si un umbral da exactamente un 5 %, no vale: tiene que ser < 5 %
    y = np.r_[np.zeros(20), np.ones(2)]
    scores = np.r_[np.arange(20), [30, 31]]
    t = threshold_at_fpr(y, scores)
    assert fpr_at_threshold(y, scores, t) == 0.0  # 1/20 = 5 % no se admite


def test_ties_take_lowest_threshold():
    # Fraudes entre dos umbrales con el mismo FPR: se elige el menor (más recall)
    y = np.array([0] * 100 + [1, 1])
    scores = np.r_[np.arange(100), [50.5, 98.5]]
    t = threshold_at_fpr(y, scores)
    assert fpr_at_threshold(y, scores, t) == 0.04
    assert t == 96


def test_auc_pr_perfect_and_step_value():
    y = np.array([0, 0, 1, 1])
    assert auc_pr(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    # Orden 1, 0, 1, 0 de mayor a menor: AP = 0.5 * 1 + 0.5 * (2/3)
    assert np.isclose(auc_pr(y, np.array([0.1, 0.8, 0.6, 0.9])), 0.5 + 0.5 * 2 / 3)


def test_fpr_ratio_min_over_max():
    # Grupo True: 1 de 4 legítimos por encima del umbral (25 %); False: 2 de 4 (50 %)
    y = np.zeros(8)
    scores = np.array([0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1])
    group = np.array([True] * 4 + [False] * 4)
    assert fpr_ratio(y, scores, 0.5, group) == 0.5
    assert fpr_ratio(y, scores, 0.5, ~group) == 0.5  # simétrico


def test_calibration_undoes_positive_class_weight():
    # Probabilidades reales ~1 % de media; el "modelo" las infla como lo haría un
    # peso de 20 en la clase positiva (desplaza el logit en log(20))
    rng = np.random.default_rng(0)
    true_p = 1 / (1 + np.exp(-rng.normal(-5, 1.2, 200_000)))
    y = rng.binomial(1, true_p)
    inflated = 1 / (1 + np.exp(-(np.log(true_p / (1 - true_p)) + np.log(20))))

    half = len(y) // 2  # primera mitad: "validación"; segunda: "test"
    calibrator = fit_calibrator(y[:half], inflated[:half])
    calibrated = calibrate(calibrator, inflated[half:])

    assert brier(y[half:], calibrated) < brier(y[half:], inflated[half:])
    assert np.isclose(brier(y[half:], calibrated), brier(y[half:], true_p[half:]), rtol=0.01)
    assert np.isclose(calibrated.mean(), y[half:].mean(), rtol=0.1)
    # mismo orden que las puntuaciones originales
    order = np.argsort(inflated[half:])
    assert np.all(np.diff(calibrated[order]) >= 0)


def test_calibration_handles_exact_zero_and_one():
    y = np.array([0, 0, 1, 0, 1, 1])
    scores = np.array([0.0, 0.0, 0.4, 0.6, 1.0, 1.0])
    probs = calibrate(fit_calibrator(y, scores), scores)
    assert np.all(np.isfinite(probs)) and np.all((probs > 0) & (probs < 1))


def test_log_loss_matches_sklearn_and_handles_zero_and_one():
    from sklearn.metrics import log_loss as sk_log_loss
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.2).astype(int)
    p = rng.uniform(0.01, 0.99, 500)
    assert np.isclose(log_loss(y, p), sk_log_loss(y, p))
    # un 0 o un 1 exactos dan una cifra finita (recorte a [1e-6, 1 - 1e-6])
    assert np.isfinite(log_loss(np.array([1, 0]), np.array([0.0, 1.0])))
    assert np.isclose(log_loss(np.array([1, 0]), np.array([0.0, 1.0])), -np.log(1e-6))

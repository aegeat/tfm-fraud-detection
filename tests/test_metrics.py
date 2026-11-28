"""Tests de src/metrics.py."""
import numpy as np

from src.metrics import fpr_at_threshold, recall_at_threshold, threshold_at_fpr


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

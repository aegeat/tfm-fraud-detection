"""Prueba mínima de las figuras que no necesitan datos."""
import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

import numpy as np

import pandas as pd

from src.figures import (
    GANTT_MODULES, GANTT_TASKS, PIPELINE_STAGES, mean_roc, percent_label, plot_gantt, plot_contrast_intervals, plot_operating_points, plot_pipeline,
    plot_reliability, reliability_curve,
)


def test_plot_pipeline_writes_image(tmp_path):
    path = tmp_path / "pipeline.png"
    plot_pipeline(path)
    assert path.stat().st_size > 0
    assert len(PIPELINE_STAGES) == 6  # dos filas de tres etapas



def test_reliability_curve_equal_count_bins():
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 0.2, 10_000)
    y = (rng.random(10_000) < probs).astype(int)  # probabilidades bien calibradas
    predicted, observed = reliability_curve(y, probs, n_bins=10)
    assert len(predicted) == 10 and np.all(np.diff(predicted) > 0)
    assert np.allclose(predicted, observed, atol=0.02)


def test_plot_reliability_writes_image(tmp_path):
    rng = np.random.default_rng(0)
    y_val, y_test = (rng.random(2000) < 0.05).astype(int), (rng.random(2000) < 0.05).astype(int)
    runs = [(rng.uniform(0.001, 0.9, 2000), rng.uniform(0.001, 0.9, 2000)) for _ in range(2)]
    path = tmp_path / "reliability.png"
    plot_reliability({"tabm": runs, "lightgbm": runs}, y_val, y_test, path)
    assert path.stat().st_size > 0


def test_mean_roc_of_perfect_scores_is_one():
    y = np.array([0] * 90 + [1] * 10)
    perfect = y + np.linspace(0, 0.1, 100)  # todos los fraudes por encima de todos los legítimos
    assert np.allclose(mean_roc(y, [perfect, perfect], np.linspace(0.01, 0.1, 5)), 1)


def test_plot_operating_points_and_contrast_write_images(tmp_path):
    rng = np.random.default_rng(0)
    y_test = (rng.random(3000) < 0.05).astype(int)
    runs = [(None, rng.normal(size=3000) + y_test) for _ in range(2)]
    summary = pd.DataFrame({
        "model": ["tabm", "lightgbm"], "selected": [True, True],
        "test_recall_own_threshold_mean": [0.55, 0.56], "test_fpr_mean": [0.06, 0.055],
        "test_recall_mean": [0.6, 0.58],
    })
    plot_operating_points({"tabm": runs, "lightgbm": runs}, summary, y_test, tmp_path / "op.png")
    contrast = {
        "dl": {"model": "tabm"}, "gbdt": {"model": "lightgbm"}, "difference": 0.009, "ci95": [0.002, 0.016],
        "robustness": {"difference": 0.009, "ci95": [0.001, 0.018]},
        "sensitivity_own_threshold": {"difference": 0.002, "ci95": [-0.006, 0.009]},
    }
    plot_contrast_intervals(contrast, tmp_path / "ci.png")
    assert (tmp_path / "op.png").stat().st_size > 0 and (tmp_path / "ci.png").stat().st_size > 0


def test_gantt_tasks_are_consistent_and_plot(tmp_path):
    for label, module, start, end, milestone, _ in GANTT_TASKS:
        assert module in GANTT_MODULES
        assert np.datetime64(start) <= np.datetime64(end), label
        if milestone is not None:
            assert np.datetime64(milestone[1]) >= np.datetime64(end), label  # el hito cierra la tarea
    plot_gantt(tmp_path / "gantt.png")
    assert (tmp_path / "gantt.png").stat().st_size > 0


def test_percent_label_uses_decimal_comma_without_trailing_zeros():
    assert [percent_label(v, None) for v in (1e-4, 1e-3, 1e-2, 0.1, 1)] == ["0,01 %", "0,1 %", "1 %", "10 %", "100 %"]

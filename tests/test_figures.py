"""Prueba mínima de las figuras que no necesitan datos."""
import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

import numpy as np

from src.figures import PIPELINE_STAGES, plot_pipeline, plot_reliability, reliability_curve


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

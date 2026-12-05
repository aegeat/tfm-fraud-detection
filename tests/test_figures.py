"""Prueba mínima de las figuras que no necesitan datos."""
import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

from src.figures import PIPELINE_STAGES, plot_pipeline


def test_plot_pipeline_writes_image(tmp_path):
    path = tmp_path / "pipeline.png"
    plot_pipeline(path)
    assert path.stat().st_size > 0
    assert len(PIPELINE_STAGES) == 6  # dos filas de tres etapas

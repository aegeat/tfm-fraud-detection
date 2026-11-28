"""Figuras para la memoria y la presentación. Uso:

    python -m src.figures --config configs/local.yaml
"""
import argparse

import matplotlib.pyplot as plt

from src.config import load_config, resolve_path
from src.data import TEST_MONTHS, TRAIN_MONTHS, VAL_MONTHS, load_data
from src.preprocessing import TARGET

# Un color por partición, el mismo en todas las figuras del proyecto
SPLIT_COLORS = {"Entrenamiento": "#257de0", "Validación": "#f47230", "Test": "#00b894"}
SPLIT_MONTHS = {"Entrenamiento": TRAIN_MONTHS, "Validación": VAL_MONTHS, "Test": TEST_MONTHS}


def plot_fraud_rate_by_month(df, path):
    """Tasa de fraude por mes, con el color de la partición a la que pertenece."""
    rate = df.groupby("month")[TARGET].mean() * 100

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for split, months in SPLIT_MONTHS.items():
        bars = ax.bar(months, rate[months], width=0.75, color=SPLIT_COLORS[split], label=split)
        ax.bar_label(bars, fmt=lambda v: f"{v:.2f}".replace(".", ","), padding=3, fontsize=9)

    ax.set_xlabel("Mes")
    ax.set_ylabel("Solicitudes fraudulentas (%)")
    ax.set_xticks(rate.index)
    ax.set_ylim(0, rate.max() * 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1))

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    config = load_config(parser.parse_args().config)

    figures_dir = resolve_path("figures")
    df = load_data(config)
    plot_fraud_rate_by_month(df, figures_dir / "fraud_rate_by_month.png")
    print(f"Figuras guardadas en {figures_dir}")

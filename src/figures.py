"""Figuras para la memoria y la presentación. Uso:

    python -m src.figures --config configs/local.yaml
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

from src.config import load_config, resolve_path
from src.data import TEST_MONTHS, TRAIN_MONTHS, VAL_MONTHS, load_data, split_by_month
from src.metrics import calibrate, fit_calibrator
from src.preprocessing import TARGET
from src.search import N_STARTUP_TRIALS, study_path

# Un color por partición, el mismo en todas las figuras del proyecto
SPLIT_COLORS = {"Entrenamiento": "#257de0", "Validación": "#f47230", "Test": "#00b894"}
SPLIT_MONTHS = {"Entrenamiento": TRAIN_MONTHS, "Validación": VAL_MONTHS, "Test": TEST_MONTHS}

# Modelos en orden fijo, con su nombre en la memoria y su color. Los cinco que se
# comparan llevan los cinco primeros colores de la paleta, siempre en este orden;
# las dos referencias van en gris, porque solo dan contexto.
MODEL_STYLES = {
    "xgboost": ("XGBoost", "#257de0"),
    "lightgbm": ("LightGBM", "#f47230"),
    "mlp": ("MLP", "#00b894"),
    "tabm": ("TabM", "#f2a600"),
    "ft_transformer": ("FT-Transformer", "#ee7fac"),
    "rf": ("Random Forest", "#8c8c8c"),
    "logreg": ("Regresión logística", "#b5b5b5"),
}
SEARCH_SEEDS = (0, 1, 2)


def decimal_comma(digits):
    """Formateador de ejes con coma decimal."""
    return lambda v, _: f"{v:.{digits}f}".replace(".", ",")


def best_so_far(study):
    """Mejor valor encontrado tras cada intento completado (en orden de intento)."""
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    values = [t.value for t in sorted(completed, key=lambda t: t.number)]
    return np.maximum.accumulate(values)


def load_search_curves(study_dir, models=MODEL_STYLES, seeds=SEARCH_SEEDS):
    """{modelo: matriz (semillas × intentos)} con el mejor valor tras cada intento."""
    curves = {}
    for model in models:
        rows = []
        for seed in seeds:
            path = study_path(study_dir, model, seed)
            study = optuna.load_study(study_name=path.stem, storage=f"sqlite:///{path.as_posix()}")
            rows.append(best_so_far(study))
        curves[model] = np.vstack(rows)
    return curves


def plot_search_curves(curves, path):
    """Mejor recall en validación frente al número de intentos: media de las
    semillas (línea) y rango entre la peor y la mejor semilla (banda)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, (label, color) in MODEL_STYLES.items():
        values = curves[model]
        x = np.arange(1, values.shape[1] + 1)
        ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, values.mean(axis=0), color=color, linewidth=2, label=label)

    # Fin de la fase aleatoria de TPE
    ax.axvline(N_STARTUP_TRIALS, color="#c2c2c2", linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate(
        f"Fin de los {N_STARTUP_TRIALS} intentos aleatorios", xy=(N_STARTUP_TRIALS, 0), xycoords=("data", "axes fraction"),
        xytext=(4, 4), textcoords="offset points", fontsize=8, color="#666666",
    )

    ax.set_xlabel("Número de intentos")
    ax.set_ylabel("Mejor recall al 5 % de FPR (validación)")
    ax.set_xlim(1, 100)
    ax.yaxis.set_major_formatter(decimal_comma(3))
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", length=0)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, 0.5))

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# Etapas del flujo experimental: (título, líneas de detalle). Una línea que empieza
# por el nombre de una partición lleva delante un cuadrado con su color.
PIPELINE_STAGES = [
    ("1. Datos", ["BAF Base (NeurIPS 2022)", "1.000.000 solicitudes, 8 meses", "Fraude: 1,1 %",
                  "29 variables de entrada"]),
    ("2. Partición temporal", ["Entrenamiento: meses 0–4", "Validación: mes 5", "Test: meses 6–7",
                               "Transformaciones ajustadas", "solo con entrenamiento"]),
    ("3. Preprocesado por familia", ["GBDT: categóricas nativas", "Random Forest: códigos enteros",
                                     "Logística: one-hot y escalado", "Redes: cuantiles, embeddings",
                                     "e indicadores de ausencia"]),
    ("4. Búsqueda", ["Optuna con TPE", "7 modelos × 3 semillas", "× 100 intentos = 2.100",
                                   "Criterio: recall al 5 % de FPR", "en validación"]),
    ("5. Evaluación final", ["3 configuraciones por modelo", "× 5 semillas = 105 ejecuciones",
                             "Umbral: 5 % de FPR", "en validación", "Energía con CodeCarbon"]),
    ("6. Contraste en test", ["Mejor GBDT frente a mejor DL", "(elegidos por validación)",
                              "Bootstrap pareado:", "10.000 remuestreos, IC 95 %", "Test usado una sola vez"]),
]


def plot_pipeline(path):
    """Diagrama del flujo experimental: seis etapas en dos filas de tres, leídas
    de izquierda a derecha; el conector baja del final de la primera fila al
    principio de la segunda."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    box_w, box_h, gap_x, gap_y = 3.0, 2.2, 0.5, 0.8
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.set_xlim(-0.05, 3 * box_w + 2 * gap_x + 0.05)  # pequeño margen para que no se corten los bordes
    ax.set_ylim(-0.05, 2 * box_h + gap_y + 0.05)
    ax.axis("off")
    arrow = dict(arrowstyle="-|>", color="#8c8c8c", linewidth=1.2, mutation_scale=12)

    for i, (title, lines) in enumerate(PIPELINE_STAGES):
        row, col = divmod(i, 3)
        x0 = col * (box_w + gap_x)
        y0 = (1 - row) * (box_h + gap_y)
        # Solo la última etapa toca el test: se marca con el color del test
        edge = SPLIT_COLORS["Test"] if i == len(PIPELINE_STAGES) - 1 else "#c2c2c2"
        ax.add_patch(FancyBboxPatch((x0, y0), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor="#f6f6f6", edgecolor=edge, linewidth=1.2))
        ax.text(x0 + 0.15, y0 + box_h - 0.18, title, fontsize=8.5, fontweight="bold", color="#222222", va="top")
        for j, line in enumerate(lines):
            y = y0 + box_h - 0.65 - j * 0.32
            x = x0 + 0.15
            split = next((s for s in SPLIT_COLORS if line.startswith(s)), None)
            if split:  # cuadrado con el color de la partición (el mismo que en la Figura 2)
                ax.add_patch(Rectangle((x, y - 0.1), 0.2, 0.2, color=SPLIT_COLORS[split]))
                x += 0.3
            ax.text(x, y, line, fontsize=7.5, color="#444444", va="center")

        # Flecha hacia la etapa siguiente dentro de la misma fila
        if col < 2 and i < len(PIPELINE_STAGES) - 1:
            yc = y0 + box_h / 2
            ax.annotate("", xy=(x0 + box_w + gap_x - 0.06, yc), xytext=(x0 + box_w + 0.06, yc), arrowprops=arrow)

    # Conector de la etapa 3 (arriba a la derecha) a la 4 (abajo a la izquierda)
    x_from, x_to = 2 * (box_w + gap_x) + box_w / 2, box_w / 2
    y_mid = box_h + gap_y / 2
    ax.plot([x_from, x_from, x_to], [box_h + gap_y - 0.06, y_mid, y_mid], color="#8c8c8c", linewidth=1.2)
    ax.annotate("", xy=(x_to, box_h + 0.06), xytext=(x_to, y_mid), arrowprops=arrow)

    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=300)
    plt.close(fig)


CONTENDERS = ("xgboost", "lightgbm", "tabm", "ft_transformer")


def reliability_curve(y_true, probs, n_bins=10):
    """Puntos del diagrama de fiabilidad con tramos de igual número de filas
    (cuantiles de la probabilidad): probabilidad media predicha y frecuencia
    observada de fraude en cada tramo. Con un 1 % de fraudes, los tramos de igual
    anchura dejarían casi todas las filas en el primero."""
    order = np.argsort(probs, kind="stable")
    bins = np.array_split(order, n_bins)
    predicted = np.array([probs[b].mean() for b in bins])
    observed = np.array([y_true[b].mean() for b in bins])
    return predicted, observed


def load_selected_scores(final_dir, models=CONTENDERS):
    """{modelo: [(puntuaciones de validación, de test), una por semilla]} de la
    configuración elegida por validación (`configs_summary.csv`)."""
    summary = pd.read_csv(final_dir / "configs_summary.csv")
    selected = summary[summary["selected"]].set_index("model")["search_seed"]
    scores = {}
    for model in models:
        paths = sorted((final_dir / "predictions").glob(f"{model}_cfg{selected[model]}_seed*.npz"))
        scores[model] = [(np.load(p)["val"], np.load(p)["test"]) for p in paths]
    return scores


def plot_reliability(scores, y_val, y_test, path, n_bins=10):
    """Diagrama de fiabilidad en test de los contendientes, con la salida directa del
    modelo (izquierda) y tras Platt ajustado en validación (derecha). Se juntan las
    5 semillas de cada modelo. Ejes logarítmicos: casi todas las probabilidades
    son pequeñas."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    titles = ("Salida del modelo", "Tras recalibrar con Platt (validación)")
    for ax, title, use_platt in zip(axes, titles, (False, True)):
        for model, runs in scores.items():
            label, color = MODEL_STYLES[model]
            probs = []
            for val, test in runs:
                probs.append(calibrate(fit_calibrator(y_val, val), test) if use_platt else test)
            predicted, observed = reliability_curve(np.tile(y_test, len(runs)), np.concatenate(probs), n_bins)
            ax.plot(predicted, observed, marker="o", markersize=4, linewidth=1.5, color=color, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        low, high = 1e-4, 1
        ax.plot([low, high], [low, high], color="#c2c2c2", linewidth=1, linestyle=(0, (3, 3)))
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Probabilidad media predicha")
        ax.grid(color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.tick_params(colors="#666666")
    axes[0].set_ylabel("Frecuencia observada de fraude")
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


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
    ax.yaxis.set_major_formatter(decimal_comma(1))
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
    plot_pipeline(figures_dir / "pipeline.png")
    df = load_data(config)
    plot_fraud_rate_by_month(df, figures_dir / "fraud_rate_by_month.png")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    curves = load_search_curves(resolve_path(config["results_dir"]) / "optuna")
    plot_search_curves(curves, figures_dir / "search_curves.png")

    _, val, test = split_by_month(df)
    scores = load_selected_scores(resolve_path(config["results_dir"]) / "final")
    plot_reliability(scores, val[TARGET].to_numpy(), test[TARGET].to_numpy(), figures_dir / "reliability.png")
    print(f"Figuras guardadas en {figures_dir}")

"""Figuras para la memoria y la presentación. Uso:

    python -m src.figures --config configs/local.yaml
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import load_config, resolve_path
from src.data import TEST_MONTHS, TRAIN_MONTHS, VAL_MONTHS, load_data, split_by_month
from src.metrics import TARGET_FPR, calibrate, fit_calibrator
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


def percent_label(value, _):
    """Etiqueta de un eje de probabilidad en porcentaje, con coma decimal y sin
    ceros sobrantes: 0,0001 -> "0,01 %", 0,1 -> "10 %", 1 -> "100 %"."""
    return f"{100 * value:.4f}".rstrip("0").rstrip(".").replace(".", ",") + " %"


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


STRONG_MODELS = ("xgboost", "lightgbm", "mlp", "tabm", "ft_transformer")


def style_axes(ax):
    """Estilo común: rejilla horizontal suave, sin bordes superior ni derecho."""
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", length=0)


def plot_search_curves(curves, path, zoom_from=10):
    """Mejor recall en validación frente al número de intentos: media de las
    semillas (línea) y rango entre la peor y la mejor semilla (banda). Panel
    izquierdo: los siete modelos; derecho: ampliación de los cinco más fuertes a
    partir del intento `zoom_from` (la regresión logística y Random Forest obligan
    a ampliar mucho el eje del primero)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    panels = ((axes[0], MODEL_STYLES), (axes[1], {m: MODEL_STYLES[m] for m in STRONG_MODELS}))
    for ax, styles in panels:
        for model, (label, color) in styles.items():
            values = curves[model]
            x = np.arange(1, values.shape[1] + 1)
            ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, values.mean(axis=0), color=color, linewidth=2, label=label)
        # Fin de la fase aleatoria de TPE
        ax.axvline(N_STARTUP_TRIALS, color="#c2c2c2", linewidth=1, linestyle=(0, (3, 3)))
        ax.set_xlabel("Número de intentos")
        ax.set_xlim(1, 100)
        ax.yaxis.set_major_formatter(decimal_comma(3))
        style_axes(ax)
    axes[0].annotate(
        f"Fin de los {N_STARTUP_TRIALS} intentos aleatorios", xy=(N_STARTUP_TRIALS, 0), xycoords=("data", "axes fraction"),
        xytext=(4, 4), textcoords="offset points", fontsize=8, color="#666666",
    )
    axes[0].set_ylabel("Mejor recall al 5 % de FPR (validación)")
    axes[0].set_title("Los siete modelos", fontsize=10)

    strong = np.vstack([curves[m][:, zoom_from - 1:] for m in STRONG_MODELS])
    pad = 0.0005
    axes[1].set_xlim(zoom_from, 100)
    axes[1].set_ylim(strong.min() - pad, strong.max() + pad)
    axes[1].set_title(f"Ampliación: cinco modelos más fuertes, desde el intento {zoom_from}", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncols=len(labels), loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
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
                              "Bootstrap pareado:", "10.000 remuestreos, IC 95 %", "Test: fuera de la selección"]),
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
        # Etiquetas en porcentaje (0,01 % ... 100 %) en lugar de potencias de 10
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(percent_label)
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


def mean_roc(y_true, scores_list, fpr_grid):
    """Recall medio de varias semillas en cada FPR de `fpr_grid` (promedio vertical
    de sus curvas ROC)."""
    tprs = []
    for scores in scores_list:
        fpr, tpr, _ = roc_curve(y_true, scores)
        tprs.append(np.interp(fpr_grid, fpr, tpr))
    return np.mean(tprs, axis=0)


def plot_operating_points(scores, summary, y_test, path, fpr_range=(0.045, 0.066), recall_range=(0.53, 0.61)):
    """Curva ROC en test ampliada alrededor del 5 % de FPR (media de las 5
    semillas) y, sobre ella, dos puntos de operación de cada contendiente: con el
    umbral fijado en el propio test (FPR del 5 %, círculo vacío) y con el umbral de
    validación (círculo lleno). La distancia entre los dos puntos de un modelo es
    lo que se desplaza su umbral de validación al aplicarlo al test."""
    selected = summary[summary["selected"]].set_index("model")
    grid = np.linspace(*fpr_range, 400)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.axvline(TARGET_FPR, color="#c2c2c2", linewidth=1, linestyle=(0, (3, 3)))
    for model, runs in scores.items():
        label, color = MODEL_STYLES[model]
        ax.plot(grid, mean_roc(y_test, [test for _, test in runs], grid), color=color, linewidth=1.6, label=label)
        own = (TARGET_FPR, selected.loc[model, "test_recall_own_threshold_mean"])
        val = (selected.loc[model, "test_fpr_mean"], selected.loc[model, "test_recall_mean"])
        ax.plot(*own, marker="o", markersize=7, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.5,
                zorder=5)
        ax.plot(*val, marker="o", markersize=7, color=color, markeredgecolor="white", markeredgewidth=1, zorder=5)
    ax.set_xlim(*fpr_range)
    ax.set_ylim(*recall_range)
    ax.set_xticks(np.arange(fpr_range[0], fpr_range[1] + 1e-9, 0.005))
    ax.set_xlabel("FPR en test")
    ax.set_ylabel("Recall en test")
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.1f} %".replace(".", ","))
    ax.yaxis.set_major_formatter(decimal_comma(2))
    style_axes(ax)
    # Leyenda de modelos y, aparte, de los dos tipos de punto
    model_legend = ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.add_artist(model_legend)
    markers = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="white", markeredgecolor="#666666",
                   label="Umbral fijado en test (FPR del 5 %)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, color="#666666", label="Umbral de validación"),
    ]
    ax.legend(handles=markers, frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# Intervalos de la Tabla 12 de la memoria: (clave en contrast.json, etiqueta)
CONTRAST_ROWS = (
    (None, "Contraste principal\n(umbral de validación)"),
    ("robustness", "Robustez\n(+ umbral y semillas)"),
    ("sensitivity_own_threshold", "Sensibilidad\n(umbral fijado en test)"),
)


def plot_contrast_intervals(contrast, path):
    """Diferencia de recall en test (mejor DL menos mejor GBDT) e IC 95 % de los
    tres análisis de `contrast.json`, frente a la línea del 0."""
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for row, (key, label) in enumerate(CONTRAST_ROWS):
        item = contrast if key is None else contrast[key]
        low, high = item["ci95"]
        color = "#257de0" if low > 0 else "#8c8c8c"  # azul si el IC excluye el 0
        ax.plot([low, high], [row, row], color=color, linewidth=2.5, solid_capstyle="round")
        ax.plot(item["difference"], row, marker="o", markersize=7, color=color)
        ax.annotate(
            f"{item['difference']:+.4f}  [{low:.4f}; {high:.4f}]".replace(".", ",").replace("-", "−"), xy=(high, row),
            xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color="#444444",
        )
    ax.axvline(0, color="#666666", linewidth=1)
    ax.set_yticks(range(len(CONTRAST_ROWS)), [label for _, label in CONTRAST_ROWS], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-0.01, 0.03)
    ax.set_xticks(np.arange(-0.01, 0.031, 0.01))
    dl, gbdt = MODEL_STYLES[contrast["dl"]["model"]][0], MODEL_STYLES[contrast["gbdt"]["model"]][0]
    ax.set_xlabel(f"Diferencia de recall en test ({dl} − {gbdt})")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ",").replace("-", "−"))
    style_axes(ax)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# Planificación (Figura 1 de la memoria). Módulos de la asignatura: (nombre, color)
GANTT_MODULES = {
    "M1": ("Definición y planificación", "#257de0"),
    "M2": ("Estado del arte", "#f47230"),
    "M3": ("Diseño e implementación", "#00b894"),
    "M4": ("Memoria y presentación", "#f2a600"),
    "M5": ("Defensa", "#ee7fac"),
}
# Tareas: (código y nombre, módulo, inicio, fin incluido, hito al final o None,
# opcional). Fechas de la planificación oficial (sección 1.6 y Tabla 1).
GANTT_TASKS = [
    ("T0 Propuesta", "M1", "2026-10-01", "2026-10-04", ("Propuesta", "2026-10-04"), False),
    ("T1 Búsqueda bibliográfica", "M2", "2026-10-05", "2026-10-15", None, False),
    ("T2 Redacción del estado del arte", "M2", "2026-10-13", "2026-10-25", ("Estado del arte", "2026-10-25"), False),
    ("T3 Entorno y datos", "M3", "2026-10-19", "2026-10-22", None, False),
    ("T4 Análisis exploratorio", "M3", "2026-10-22", "2026-11-01", None, False),
    ("T5 Pipeline y prueba piloto", "M3", "2026-11-02", "2026-11-08", None, False),
    ("T6 Optimización: GBDT y referencia", "M3", "2026-11-09", "2026-11-15", None, False),
    ("T7 Optimización: redes neuronales", "M3", "2026-11-09", "2026-11-29", None, False),
    ("T8 Evaluación y contraste", "M3", "2026-11-30", "2026-12-06", None, False),
    ("T9 Ampliación (opcional)", "M3", "2026-12-07", "2026-12-13", ("Implementación", "2026-12-15"), True),
    ("T10 Redacción de la memoria", "M4", "2026-11-02", "2026-12-20", ("Preliminar", "2026-12-20"), False),
    ("T11 Revisión según feedback", "M4", "2026-12-21", "2026-12-27", ("Memoria final", "2026-12-27"), False),
    ("T12 Presentación audiovisual", "M4", "2026-12-28", "2027-01-05", ("Vídeo", "2027-01-05"), False),
    ("T13 Documentación para el tribunal", "M5", "2027-01-06", "2027-01-08", ("Tribunal", "2027-01-08"), False),
    ("T14 Defensa (fecha por confirmar)", "M5", "2027-01-09", "2027-01-18", None, True),
]
GANTT_DECISION = ("Decisión sobre la ampliación", "2026-12-06", "T8 Evaluación y contraste")
SPANISH_MONTHS = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")


def plot_gantt(path, tasks=GANTT_TASKS, decision=GANTT_DECISION):
    """Diagrama de Gantt de la planificación, pensado para una página vertical:
    una fila por tarea, coloreada por módulo, y cada entrega como un rombo al final
    de la tarea que la cierra. Las horas y las dependencias están en la Tabla 1."""
    day = np.timedelta64(1, "D")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    for row, (label, module, start, end, milestone, optional) in enumerate(tasks):
        color = GANTT_MODULES[module][1]
        start, end = np.datetime64(start), np.datetime64(end) + day  # fin incluido
        width = (end - start) / day
        if optional:  # tarea opcional o sin fecha cerrada: rayada
            ax.barh(row, width, left=start, height=0.6, color="white", edgecolor=color, hatch="////", linewidth=1)
        else:
            ax.barh(row, width, left=start, height=0.6, color=color)
        if milestone is not None:
            name, date = milestone
            date = np.datetime64(date) + day / 2
            ax.plot(date, row, marker="D", markersize=7, color="#222222", zorder=5)
            when = date.astype(object)
            ax.annotate(f"{name} ({when.day} {SPANISH_MONTHS[when.month - 1]})", xy=(date, row), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=8.5, fontweight="bold", color="#222222")
    # Punto de decisión sobre la ampliación (OS5)
    name, date, task = decision
    row = [t[0] for t in tasks].index(task)
    date = np.datetime64(date) + day / 2
    ax.plot(date, row, marker="D", markersize=7, markerfacecolor="white", markeredgecolor="#222222",
            markeredgewidth=1.3, zorder=5)
    when = date.astype(object)
    ax.annotate(f"{name} ({when.day} {SPANISH_MONTHS[when.month - 1]})", xy=(date, row), xytext=(7, 0),
                textcoords="offset points", va="center", fontsize=8.5, color="#222222")

    ax.set_yticks(range(len(tasks)), [t[0] for t in tasks], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(np.datetime64("2026-09-28"), np.datetime64("2027-02-10"))  # margen para las etiquetas
    # Una línea por semana (lunes) y una etiqueta cada dos semanas
    mondays = np.arange(np.datetime64("2026-09-28"), np.datetime64("2027-01-26"), 7 * day)
    ax.set_xticks(mondays[1::2], [
        f"{m.astype(object).day} {SPANISH_MONTHS[m.astype(object).month - 1]}" for m in mondays[1::2]
    ], fontsize=8.5)
    ax.set_xticks(mondays, minor=True)
    ax.grid(axis="x", which="both", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors="#444444", length=0, which="both")

    # Leyenda: módulos y símbolos
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=f"{code} {name}")
               for code, (name, color) in GANTT_MODULES.items()]
    handles += [
        plt.Line2D([], [], marker="D", linestyle="", color="#222222", label="Entrega"),
        plt.Line2D([], [], marker="D", linestyle="", markerfacecolor="white", markeredgecolor="#222222",
                   label="Punto de decisión"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#8c8c8c", hatch="////",
                      label="Opcional o sin fecha cerrada"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncols=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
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
    plot_gantt(figures_dir / "gantt.png")
    df = load_data(config)
    plot_fraud_rate_by_month(df, figures_dir / "fraud_rate_by_month.png")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    curves = load_search_curves(resolve_path(config["results_dir"]) / "optuna")
    plot_search_curves(curves, figures_dir / "search_curves.png")

    _, val, test = split_by_month(df)
    scores = load_selected_scores(resolve_path(config["results_dir"]) / "final")
    plot_reliability(scores, val[TARGET].to_numpy(), test[TARGET].to_numpy(), figures_dir / "reliability.png")
    final_dir = resolve_path(config["results_dir"]) / "final"
    summary = pd.read_csv(final_dir / "configs_summary.csv")
    plot_operating_points(scores, summary, test[TARGET].to_numpy(), figures_dir / "operating_points.png")
    contrast = json.loads((final_dir / "contrast.json").read_text(encoding="utf-8"))
    plot_contrast_intervals(contrast, figures_dir / "contrast_intervals.png")
    print(f"Figuras guardadas en {figures_dir}")

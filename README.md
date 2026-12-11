# Evaluación comparativa de gradient boosting y deep learning para datos tabulares en la detección de fraude en la apertura de cuentas bancarias

Código del Trabajo Fin de Máster de Andres Egea (UOC, 2026). Compara, con el mismo
presupuesto de optimización, gradient boosting (XGBoost, LightGBM) y deep learning
tabular (FT-Transformer, TabM) en la detección de fraude en la apertura de cuentas
bancarias, con el conjunto de datos Bank Account Fraud (BAF Base, NeurIPS 2022).
Como referencia se incluyen regresión logística, Random Forest y un MLP.

**Hipótesis:** el mejor modelo de deep learning tabular supera al mejor GBDT en
recall al 5 % de FPR en test. Se confirma si el límite inferior del IC 95 % (bootstrap
pareado) de la diferencia es mayor que 0.

## Resultado principal

Mejor modelo de cada familia, elegido solo con validación (media de 5 semillas de
entrenamiento). Detalle en `results/final/`.

| Contraste: TabM − LightGBM | Diferencia de recall en test | IC 95 % |
|---|---|---|
| Principal, preregistrado (umbral fijado en validación) | +0,0093 | [0,0023; 0,0163] |
| Robustez (remuestrea también validación y semillas) | +0,0093 | [0,0014; 0,0180] |
| Sensibilidad (umbral fijado en test, FPR del 5 % exacto) | +0,0019 | [−0,0062; 0,0091] |

La hipótesis se confirma, pero la ventaja procede de que el umbral de TabM se traduce
en un FPR algo mayor en test (6,27 % frente a 5,97 %); con el mismo FPR, los dos
modelos no se distinguen. Los análisis de robustez y de sensibilidad se decidieron
después de ver el test (ver `docs/decisiones.md`).

## Estructura

```
src/            código (todo ejecutable desde línea de comandos)
  models/       los 7 modelos con una interfaz común
  data.py       carga y partición temporal (train: meses 0-4, val: 5, test: 6-7)
  preprocessing.py  preprocesado de cada familia
  metrics.py    umbral al 5 % de FPR, recall, AUC-PR, Brier calibrado, cociente de FPR
  search.py     búsqueda de hiperparámetros (Optuna, TPE)
  evaluate.py   evaluación final (3 configuraciones × 5 semillas, energía con CodeCarbon)
  analyze.py    métricas, elección por validación y bootstrap pareado
  figures.py    figuras de la memoria
tests/          tests (pytest)
configs/        rutas y parámetros de cada entorno (local, RunPod, Kaggle)
docs/           decisiones de diseño, datos, fuentes verificadas y costes medidos
notebooks/      análisis exploratorio (EDA)
results/        estudios de Optuna (SQLite) y resultados finales (JSON, CSV, predicciones)
figures/        figuras generadas por el código
scripts/        instrucciones para lanzar en GPU (RunPod, Kaggle)
```

## Instalación

Python 3.12. En local (CPU):

```
python -m venv .venv
.venv\Scripts\activate          # Windows; en Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

`requirements.txt` fija las versiones de todas las librerías salvo PyTorch:
`requirements-dev.txt` añade PyTorch para CPU y las herramientas de desarrollo. En
GPU se usa el PyTorch de la imagen (2.8.0 con CUDA 12.9 en RunPod); ver
`scripts/runpod_launcher.md`.

## Datos

El dataset no se incluye en el repositorio. Se descarga de Kaggle
(<https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022>)
y el archivo `Base.csv` se copia en `datasets/` (la carpeta se define en
`data_dir` del archivo de configuración). Descripción y tratamiento de los ausentes
en `docs/datos.md`.

## Ejecución

Todos los scripts leen las rutas de un archivo de `configs/`. Orden:

```
# 1. Búsqueda de hiperparámetros: 100 intentos por modelo y semilla (0, 1, 2)
python -m src.search --config configs/local.yaml --model xgboost --n-trials 100 --seed 0

# 2. Evaluación final: mejor configuración de cada búsqueda × 5 semillas (100-104)
python -m src.evaluate --config configs/local.yaml --model xgboost

# 3. Análisis: métricas, elección por validación y bootstrap pareado (lee el test)
python -m src.analyze --config configs/local.yaml

# 4. Figuras
python -m src.figures --config configs/local.yaml

# Tests
python -m pytest -q
```

Modelos: `logreg`, `rf`, `xgboost`, `lightgbm`, `mlp`, `tabm`, `ft_transformer`.
Los estudios de Optuna (`results/optuna/`) y las predicciones de la evaluación final
(`results/final/predictions/`) están en el repositorio, así que los pasos 3 y 4 se
pueden repetir sin reentrenar. Los modelos entrenados no se incluyen por tamaño.

## Hardware y tiempos

| Modelos | Máquina | Búsqueda (3 × 100 intentos) | Evaluación final (15 entrenamientos por modelo) |
|---|---|---|---|
| Logística, Random Forest, XGBoost, LightGBM | Portátil, Intel Core i7-10510U (4 núcleos, 8 hilos), 16 GB, Windows 11 | 28,1 h en total | ~1,7 h en total |
| MLP, TabM, FT-Transformer | NVIDIA RTX 5090 (32 GB) en RunPod | 63,6 h en total | ≤ 3,3 h en total |

El análisis (paso 3) tarda unos 10 min en el portátil. Desglose por modelo en
`docs/costes.md`. La energía se midió con CodeCarbon 3.3.3; las cifras de las dos
máquinas no son comparables entre sí (distinto hardware y método de medida).

## Licencias

- **Código:** MIT (ver `LICENSE.txt`).
- **Datos:** el dataset BAF no forma parte de este repositorio y tiene su propia
  licencia, CC BY-NC-SA 4.0 (Creative Commons Reconocimiento-NoComercial-CompartirIgual),
  según su página de Kaggle. Sus autores indican que
  debe usarse solo para evaluar métodos de ML y de ML justo, y que los modelos
  entrenados con él no deben emplearse en detección de fraude real (Jesus et al.,
  2022, sección 5).

## Referencia del dataset

Jesus, S., Pombal, J., Alves, D., Cruz, A. F., Saleiro, P., Ribeiro, R. P., et al.
(2022). Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets
for ML Evaluation. *Advances in Neural Information Processing Systems 35* (Datasets
and Benchmarks Track).

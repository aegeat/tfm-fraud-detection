# Coste computacional de los modelos

Tiempos medidos durante el desarrollo, para la memoria. La búsqueda de
hiperparámetros iguala el número de intentos N entre modelos, pero no el tiempo:
cada intento cuesta muy distinto según el modelo.

Las cifras definitivas de la memoria saldrán de las ejecuciones reales:
- tiempo de entrenamiento de cada intento: lo guarda la búsqueda en SQLite
  (`train_seconds` de cada intento, en `results/optuna/<modelo>.db`);
- tiempo y energía de la evaluación final con 5 semillas: CodeCarbon (pendiente).

Las de este documento son orientativas (pilotos y pruebas de desarrollo).

Cuidado al comparar: los modelos se ejecutarán en hardware distinto (GBDT y
referencias en CPU local; redes en GPU de Kaggle). Hay que indicar el hardware
junto a cada tiempo.

## Hardware

- **Local:** Windows 11, CPU de 8 núcleos, sin GPU.
- **GPU (Kaggle):** 2 × Tesla T4, `torch` 2.11.0+cu130, Python 3.13 (ver
  `docs/fuentes.md`). Cuota: 30 h de GPU por semana (sin usar a 2026-11-28).

## Mediciones en local (CPU, Base completo: 675.666 filas de train)

### Pruebas de un solo entrenamiento con hiperparámetros por defecto

Fecha: 2026-11-28. Comando: `python -m src.train` (o equivalente).

| Modelo | Configuración | Tiempo | Detalle |
|---|---|---|---|
| Regresión logística | `C = 1`, sin ponderar | 6,4 s | |
| Random Forest | 100 árboles, `min_samples_leaf = 20` | 137 s | antes del cambio a 50 árboles |
| XGBoost | `max_depth = 6`, `lr = 0,1` | 28,8 s | parada temprana en la ronda 121 (máx. 2.000, paciencia 50 en ese momento) |
| LightGBM | `num_leaves = 31`, `lr = 0,1` | 7,1 s | parada temprana en la ronda 69 (íd.) |
| MLP | 3 bloques de 256 | 32 s por época | 3 épocas de prueba |
| TabM | 2 bloques de 256, k = 32 | 764 s por época | 1 época de prueba |

### Coste por ronda de los GBDT (40 rondas, `lr = 0,05`)

| Modelo | Configuración | Segundos por ronda |
|---|---|---|
| XGBoost | `max_depth` 4 / 8 / 14 | 0,16 / 0,33 / 0,46 |
| LightGBM | `num_leaves` 31 / 256 / 768 | 0,08 / 0,12 / 0,17 |

### Prueba piloto de la búsqueda (5 intentos, semilla 0)

Fecha: 2026-11-28. Configuración vigente: GBDT con máximo de 3.000 árboles y
paciencia de 100; Random Forest con 100 árboles (luego se redujo a 50).

| Modelo | Tiempo medio por intento | Mejor recall al 5 % FPR (val) |
|---|---|---|
| Regresión logística | 6,5 s | 0,512 |
| Random Forest (100 árboles) | 223 s | 0,502 |
| Random Forest (50 árboles, repetida tras el cambio) | 145 s | 0,497 |
| XGBoost | 46,2 s | 0,535 |
| LightGBM | 36,6 s | 0,530 |

En los GBDT el tiempo depende sobre todo de la tasa de aprendizaje, que fija en
qué ronda para la parada temprana. Reentrenando intentos de la piloto:

| Intento | `lr` | Mejor ronda | Tiempo |
|---|---|---|---|
| XGBoost 2 | 0,73 | 5 | 22 s |
| XGBoost 4 | 0,019 | 505 | 117 s |
| LightGBM 2 | 0,31 | 10 | 13 s |
| LightGBM 3 | 0,033 | 239 | 32 s |

## Pendiente

- MLP, TabM y FT-Transformer en GPU (piloto en Kaggle). FT-Transformer no se llegó
  a medir en CPU: una época no terminó en más de una hora de pruebas.
- Fijar N con todos los costes por intento.

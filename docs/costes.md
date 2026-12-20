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

- **Local:** portátil Lenovo (modelo 20RD0011GE), Windows 11, Intel Core i7-10510U
  a 1,80 GHz (4 núcleos y 8 hilos), 16 GB de RAM, sin GPU. Las "8 CPU" que aparecen
  en otras partes de este documento son los 8 hilos.
- **GPU (Kaggle):** 2 × Tesla T4, `torch` 2.11.0+cu130, Python 3.13 (ver
  `docs/fuentes.md`). Cuota: 30 h de GPU por semana (sin usar a 2026-11-28).
  Solo para la piloto inicial (MLP y TabM).
- **GPU (RunPod, plataforma definitiva de las redes):** 1 × RTX 5090 (32 GB),
  Secure Cloud, 1,39 $/h; CPU AMD EPYC 9554 (unas 31 CPU asignadas al Pod); Python 3.12.3, `torch` 2.8.0+cu129
  (ver `docs/fuentes.md`).

## Mediciones en local (CPU, Base completo: 675.666 filas de train)

### Búsqueda completa de los modelos de CPU (N = 100, semillas 0, 1 y 2)

Del 2026-11-29 a las 18:40 al 2026-11-30 a las 22:46 (hora local), en serie y sin
interrupciones: **28,1 h** en total, de las que 27,2 h son de entrenamiento
(`train_seconds`). El resto es la evaluación en validación. Hardware registrado en
cada intento: Intel64 Family 6 Model 142 (8 hilos), Windows 11, Python 3.12.10.
Duración de cada búsqueda (del primer intento al último):

| Modelo | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|
| Regresión logística | 0,22 h | 0,20 h | 0,17 h |
| Random Forest | 1,37 h | 1,48 h | 1,40 h |
| XGBoost | 4,30 h | 7,37 h | 3,05 h |
| LightGBM | 3,06 h | 2,33 h | 3,10 h |

La semilla 1 de XGBoost tardó más del doble que las otras porque TPE exploró tasas
de aprendizaje bajas, que necesitan muchos más árboles.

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

## Mediciones en Kaggle (GPU Tesla T4, Base completo)

### Una época con hiperparámetros por defecto

Fecha: 2026-11-29. Comando: `python -m src.train --config configs/kaggle.yaml --model <red> --max-epochs 1`.
Entorno: Python 3.13.16, `torch` 2.11.0+cu130, CUDA 13.0, 1 × Tesla T4 (de 2),
4 núcleos de CPU. El tiempo incluye una época de entrenamiento y la evaluación
en validación de esa época.

| Red | Configuración por defecto | Tiempo (1 época) | En CPU local | Recall al 5 % FPR (val) |
|---|---|---|---|---|
| MLP | 3 bloques de 256 | 4,9 s | 32-47 s | 0,526 |
| TabM | 2 bloques de 256, k = 32 | 23,5 s | 764 s | 0,542 |
| FT-Transformer | 3 bloques, `d_block` 192 | 78,8 s | no terminó en > 1 h | 0,532 |

### Una época en RunPod (RTX 5090)

Fecha: 2026-11-29. Mismo comando con `configs/runpod.yaml`. Entorno: Python 3.12.3,
`torch` 2.8.0+cu129, 1 × RTX 5090, CPU AMD EPYC 9554 (unas 31 CPU asignadas).

| Red | Tiempo (1 época) | Frente a la T4 | Recall al 5 % FPR (val) |
|---|---|---|---|
| MLP | 3,2 s | 1,5× más rápida | 0,525 |
| TabM | 4,4 s | 5,3× | 0,542 |
| FT-Transformer | 11,3 s | 7,0× | 0,530 |

El recall coincide con el de la T4 (diferencias en la tercera cifra), así que
cambiar de GPU no cambia los resultados. Cuanto más grande es el modelo, más se
nota la GPU. En el MLP pesa más el coste fijo por lote, que no depende de ella.

Las configuraciones de la búsqueda pueden ser bastante más grandes que las por
defecto (TabM hasta 4 bloques de 1.024; FT-Transformer hasta 6 bloques de 512).

### Prueba piloto de la búsqueda de las redes (3 intentos, semilla 0, una T4)

Fecha: 2026-11-29. Sesión interactiva de Kaggle, un modelo cada vez (la
ejecución en segundo plano se quedó 35 min en cola y se canceló).

| Red | Tiempo medio por intento | Intentos (min) | Mejor recall al 5 % FPR (val) |
|---|---|---|---|
| MLP | pendiente (el `.db` se creó en ~3 min para los 3 intentos) | | |
| TabM | 806,5 s (13,4 min) | 19,5 / 9,3 / 11,6 | 0,556 |
| FT-Transformer | pendiente | | |

TabM: el intento más largo (19,5 min) fue el de mayor tamaño (3 bloques de 464);
el más corto, 1 bloque de 144.

### Prueba piloto de la búsqueda de las redes en RunPod (3 intentos, semilla 0, RTX 5090)

Fecha: 2026-11-29. Las tres redes en serie, en segundo plano (`nohup`); ver
`scripts/runpod_launcher.md`. Es la piloto que cuenta para fijar N: las redes se
ejecutarán en esta GPU. Duración total: algo más de media hora (TabM empezó a las
16:46 y FT-Transformer terminó a las 17:15).

| Red | Tiempo medio por intento | Intentos (min) | Mejor recall al 5 % FPR (val) |
|---|---|---|---|
| MLP | 32,8 s | | 0,546 |
| TabM | 94,5 s (1,6 min) | 2,0 / 1,3 / 1,4 | 0,554 |
| FT-Transformer | 489,5 s (8,2 min) | 8,2 / 9,4 / 6,9 | 0,543 |

Los minutos por intento salen de las marcas de tiempo del log e incluyen la
evaluación; la media sale de `train_seconds`. El primer intento de TabM (3 bloques
de 464) tardó 2,0 min, frente a 19,5 min un modelo de tamaño parecido en la T4. El
de FT-Transformer (4 bloques de 312) tardó 8,2 min; en la T4 pasó de una hora sin
terminar.

### Búsqueda completa de las redes en RunPod (N = 100, RTX 5090)

Terminada el 2026-12-02 a las 16:49 UTC. Datos de los `.db` definitivos: "horas"
es la suma de la duración de los 100 intentos (entrenamiento más evaluación, sin
contar pausas); los minutos por intento son de entrenamiento (`train_seconds`).

| Red | Semilla | Horas | Min/intento (media) | Mediana | Máximo | Mejor recall (val) |
|---|---|---|---|---|---|---|
| MLP | 0 | 0,71 | 0,42 | 0,39 | 1,1 | 0,5549 |
| MLP | 1 | 1,24 | 0,73 | 0,74 | 1,3 | 0,5542 |
| MLP | 2 | 1,38 | 0,82 | 0,76 | 1,4 | 0,5542 |
| TabM | 0 (repetida) | 2,54 | 1,51 | 1,33 | 3,8 | 0,5578 |
| TabM | 1 (repetida) | 3,74 | 2,23 | 1,98 | 7,1 | 0,5563 |
| TabM | 2 | 3,90 | 2,33 | 1,96 | 7,4 | 0,5542 |
| FT-Transformer | 0 | 12,60 | 7,54 | 6,90 | 15,2 | 0,5571 |
| FT-Transformer | 1 | 29,94 | 17,93 | 20,43 | 30,5 | 0,5507 |
| FT-Transformer | 2 | 7,60 | 4,55 | 4,02 | 23,4 | 0,5528 |
| **Total** | | **63,6** | | | | |

- FT-Transformer se lleva el 79 % del tiempo de GPU.
- El coste por intento depende mucho de la zona que explore TPE: la semilla 1 de
  FT-Transformer tardó 4 veces más que la 2. Lo mismo pasa con XGBoost en local:
  con tasas de aprendizaje bajas necesita muchos más árboles.
- La semilla 2 del MLP se hizo en dos tramos: 76 intentos el 2026-11-30 y los 24
  restantes el 2026-12-02. Su archivo conserva además un intento marcado como
  "RUNNING", cortado al reiniciar el Pod; no cuenta.
- Además de estas 63,6 h, la incidencia del volumen de red costó unas 7,5 h de GPU
  (ver `docs/decisiones.md`, 2026-11-30). RunPod lo compensó con 11 $ de crédito.

**Gasto total en RunPod hasta parar el Pod (2026-12-02): 101,22 $.** Se cargaron
100 $ (50 + 35 + 15) más 11 $ de crédito, y quedan 9,78 $. Incluye la puesta a
punto, la piloto, las 63,6 h de búsqueda y la incidencia. El volumen de red se sigue
cobrando aparte (10 GB a 0,07 $/GB/mes) hasta que se borre.

Gasto en RunPod: 26,32 $ hasta 2026-11-30 11:16 UTC, incluidas las pruebas y la
piloto previas a la búsqueda (unas 19 h de Pod a ~1,40 $/h: 1,39 $/h de GPU más
los discos).

### Evaluación final (3 configuraciones × 5 semillas, 2026-12-02 y 2026-12-03)

Medias de las 5 semillas por configuración (`cfg` = semilla de la búsqueda de la que
sale). Tiempo de entrenamiento (`train_seconds`) y energía de CodeCarbon (Wh). CPU
en el portátil (CPU medida con `windows_emi`); redes en la RTX 5090 de RunPod (GPU
medida con NVML; CPU estimada con `cpu_load`, ver `docs/fuentes.md`).

| Modelo | cfg0: s / Wh | cfg1: s / Wh | cfg2: s / Wh |
|---|---|---|---|
| Regresión logística | 9 / 0,04 | 10 / 0,05 | 6 / 0,03 |
| Random Forest | 38 / 0,2 | 37 / 0,2 | 33 / 0,2 |
| XGBoost | 115 / 0,6 | 207 / 1,1 | 186 / 1,0 |
| LightGBM | 166 / 0,9 | 77 / 0,4 | 104 / 0,6 |
| MLP | 22 / 1,7 | 38 / 2,9 | 47 / 3,5 |
| TabM | 70 / 10,8 | 74 / 11,0 | 106 / 15,9 |
| FT-Transformer | 357 / 62,6 | 1.319 / 262,5 | 206 / 24,2 |

Duración total: CPU unas 1,7 h en local (2026-12-02, 18:40-20:20); GPU desde el
2026-12-03 a las 09:37 UTC hasta antes de las 12:53 UTC, hora en que ya estaba
terminada (como mucho 3,3 h; estimadas 3,7 h). Las cifras definitivas
por modelo salen de `results/final/runs_metrics.csv` (`src/analyze.py`).

### Kaggle: intentos de FT-Transformer que no llegaron a terminar

FT-Transformer, primer intento (4 bloques de 312): una época tardó unos 3,5 min
(medido en un intento que falló por falta de memoria al evaluar, ya corregido).
Repetido en sesión interactiva, llevaba más de una hora sin terminar cuando
Kaggle cerró la sesión por inactividad.

## Análisis final (`src.analyze`, 2026-12-05)

En el portátil (Intel Core i7-10510U, 16 GB): 7,3 min en total con 10.000
remuestreos. Unos 6 min son del análisis de sensibilidad, que recalcula el umbral
de 10 entrenamientos en cada remuestreo; el contraste principal tarda ~1 min.
Con el análisis de robustez añadido (2026-12-11, mismo portátil): 9,9 min en total,
así que la robustez tarda ~3 min.
Con la log-loss y los IC de la diferencia de FPR y del cociente de FPR por edad
(2026-12-20, mismo portátil): 11,7 min en total. `src.figures` completo, con el
diagrama de fiabilidad: 22 s.

## Pendiente

- FT-Transformer no se llegó a medir en CPU: una época no terminó en más de una hora
  de pruebas.

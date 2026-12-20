# Registro de decisiones de diseño

Decisiones tomadas durante el desarrollo que no venían fijadas de antemano en el
planteamiento del TFM, con el motivo de cada una. Las decisiones sobre los datos
se detallan con su evidencia en `docs/datos.md`, y lo verificado en fuentes
externas (artículos, repositorios oficiales), en `docs/fuentes.md`; aquí se resumen.

Para añadir una decisión: fecha, qué se decide y por qué, en dos o tres líneas.
Si una decisión cambia, no se borra: se marca como sustituida y se añade la nueva.

## Entorno y reproducibilidad

**2026-10-13 · Python 3.12 en local.** (SUSTITUIDA el 2026-11-28: Kaggle pasó a 3.13; ver "Kaggle".) Es la versión de Kaggle, donde se ejecutan
las redes con GPU. Así el mismo `requirements.txt` sirve en los dos sitios y no
se usa en local ninguna función que falle en Kaggle.

**2026-10-13 · Dependencias fijadas a mano con `==`, sin `pip freeze`.** `freeze`
incluye dependencias indirectas, algunas exclusivas de Windows (p. ej. `pywin32`),
que fallarían al instalarse en el Linux de Kaggle. Las de desarrollo local
(`ipykernel`) van aparte, en `requirements-dev.txt`.

**2026-10-13 · Configuración en YAML, un archivo por entorno.** `configs/local.yaml`
y `configs/kaggle.yaml`, elegidos al ejecutar con `--config`. El código no cambia
entre entornos; solo las rutas.

**2026-10-13 · Rutas relativas a la raíz del repositorio.** `resolve_path` las
calcula desde la ubicación de `src/config.py`, no desde la carpeta en la que se
ejecuta el comando. Así funcionan igual desde la terminal, desde `notebooks/` y
desde Kaggle.

**2026-10-16 · Proyecto instalado en modo editable (`pip install -e .`).** Permite
importar `src` desde cualquier carpeta, incluidos los notebooks, sin manipular
`sys.path`. El lanzador de Kaggle deberá hacer lo mismo después de clonar.

## Datos

**2026-10-14 · Atributo protegido: `customer_age >= 50`.** El texto del paper dice
"> 50", pero el código oficial de los autores usa `>= 50`, y es el que produjo los
resultados publicados. Como `customer_age` va por décadas, `>= 50` es "50 años o
más". Se usa el del código, para que el cociente de FPR sea comparable.

**2026-11-03 · Ausentes a NaN, en un paso común a todos los modelos.** El -1 en
cinco columnas y los negativos de `intended_balcon_amount`, según el datasheet. NaN
dice lo que significa; un -1 es una convención oculta que una red interpretaría
como un número. Después, cada familia trata el NaN a su manera. Ver
`missing_to_nan` en `src/data.py`.

**2026-11-03 · `intended_balcon_amount`: negativos como ausentes.** La señal
principal (tener o no un negativo, ratio de fraude 2,46 en train) se conserva con
el indicador de ausencia. Se pierde el gradiente dentro de los negativos, que es
débil (ratio 1,31 entre quintiles extremos) y no tiene interpretación si esos
valores significan "sin dato".

**2026-10-14 · Negativos de `credit_risk_score` y `velocity_6h`: se dejan tal
cual.** El datasheet los incluye en el rango de valores válidos. Eliminar las 44
filas de `velocity_6h` distorsionaría la evaluación en test.

**2026-10-14 · Se descarta `device_fraud_count`.** Es constante (siempre 0) en
Base, así que no aporta información.

**2026-10-19 · `month` no es variable de entrada.** Es la variable que define la
partición; usarla permitiría al modelo saber de qué partición viene cada fila.

**2026-11-18 · Meses de cada partición como constantes** (`TRAIN_MONTHS`,
`VAL_MONTHS`, `TEST_MONTHS` en `src/data.py`). Se ven nada más abrir el archivo y,
si cambiaran, se cambian en un solo sitio. La partición se hace por el valor de
`month`, nunca por la posición de las filas.

## Preprocesamiento

**2026-11-18 · Random Forest: categóricas codificadas como enteros y NaN nativo.**
A un árbol le basta un código entero por categoría, y es más ligero que el one-hot.
scikit-learn admite NaN en Random Forest desde la versión 1.4.

**2026-11-28 · Random Forest implementado como `prepare_rf`** (la decisión del
18-nov no tenía código). Reutiliza `prepare_gbdt` y convierte las categorías a
códigos enteros; una categoría no vista en train queda como NaN, igual que en GBDT.
Dos limitaciones asumidas: (1) el código impone un orden alfabético sin sentido y el
árbol puede hacer cortes del tipo "código <= 2"; aislar una categoría exige varios
cortes, menos eficiente que un tratamiento categórico propio, pero en BAF hay pocas
categorías y RF es solo modelo de referencia. (2) Las categóricas no tienen NaN en
train, así que el árbol no aprende qué hacer con un ausente ahí; scikit-learn envía
la muestra a la rama con más ejemplos. Es irrelevante si val y test no traen
categorías nuevas (comprobado en Base: no las traen).

**2026-11-18 · Redes: numéricas con transformación por cuantiles a una normal**
(`QuantileTransformer`). Es la que usan los autores de FT-Transformer y TabM en sus
benchmarks. Además acota los valores extremos, lo que ayuda con la deriva de las
variables `velocity_*` observada en el EDA.

**2026-11-18 · Categorías no vistas en train: índice reservado de "desconocido".**
En Base no ocurre, pero así el código no falla con las variantes del BAF ni si
alguna categoría rara no aparece en train.

**2026-11-27 · GBDT: categóricas como `category` con las categorías de train.**
Las mismas en train, val y test (`prepare_gbdt`), para que los códigos internos
coincidan entre particiones. Lo no visto en train pasa a NaN. Sin escalado.

**2026-11-27 · Regresión logística: mediana + indicador de ausencia.** NaN con la
mediana de train y una columna 0/1 por variable con ausentes (6 columnas, fijas
en `MISSING_COLUMNS`). Conserva la señal de "estar ausente" vista en el EDA.

**2026-11-27 · Regresión logística: one-hot de todas las categorías, sin agrupar.**
Las poco frecuentes (<500 filas) tienen su columna; la regularización L2 absorbe
la colinealidad. Una categoría no vista en train queda con todo ceros.

**2026-11-27 · Regresión logística: se estandarizan solo las continuas/discretas.**
Las 6 binarias (`BINARY_COLUMNS`) y los indicadores de ausencia se quedan en 0/1.
`customer_age` entra como variable de entrada (no se ha decidido excluirla).


**2026-11-27 · Tests con pytest sobre datos sintéticos** (`tests/`), para que se
ejecuten sin el dataset. `pytest` va en `requirements-dev.txt`; `scikit-learn==1.9.1` en `requirements.txt`.

**2026-11-28 · Redes: una sola función `prepare_nn` para MLP, TabM y FT-Transformer.**
Salida común (numéricas + indicadores + binarias, y categóricas como índices), así
MLP y TabM comparten tratamiento, como exige el diseño.

**2026-11-28 · Redes: QuantileTransformer con 1000 cuantiles, sin submuestreo.**
Ajustado con todo train (determinista). Los NaN se conservan al transformar y se
rellenan con 0 (centro de la normal); el indicador de ausencia los distingue.
Las binarias no se transforman (mismas `BINARY_COLUMNS` que la logística).

**2026-11-28 · Redes: índice 0 reservado para "desconocida"** en las categóricas
(las conocidas van de 1 a k). Concreta la decisión del 2026-11-18.

## Modelos

**2026-11-28 · Interfaz común con funciones y un registro.** Un archivo por modelo
en `src/models/`, todos con `prepare`, `train(params, data, seed)`, `predict(model, X)`
y `DEFAULT_PARAMS`; el diccionario `MODELS` los asocia a su nombre. Búsqueda,
evaluación y bootstrap tratan igual a los 7 modelos. Se descartan las clases con
herencia (más abstracción para lo mismo) y los envoltorios de sklearn para las
redes (ocultan el bucle de PyTorch). El preprocesado se hace una vez por modelo
(`prepare_data`) y lo reutilizan todos los intentos.

**2026-11-28 · Parada temprana con validación (mes 5) en GBDT y redes.** El número
de árboles (y de épocas) lo fija la parada temprana, no Optuna: no gasta intentos
y las dos familias reciben el mismo trato. Matiz (2026-12-11, a raíz de la revisión
del profesor): el criterio es el mismo (AUC-PR de validación), pero cada librería lo
calcula con su propia función. LightGBM (`average_precision`) y las redes
(`average_precision_score` de scikit-learn) coinciden exactamente; el `aucpr` de
XGBoost difiere ligeramente (ver docs/fuentes.md, 2026-12-11). El efecto en el
momento de parar es mínimo, pero no es literalmente la misma métrica. Limitación: validación se usa para
parar, elegir hiperparámetros y fijar el umbral, así que sus métricas son algo
optimistas (igual para todos); el test no se ve afectado.

**2026-11-28 · La parada temprana vigila el AUC-PR de validación.** Es de
ordenación, se centra en la clase positiva y no depende del peso de clase; el
recall al 5 % de FPR oscila demasiado entre rondas y el log loss mide calibración.
Máximo de 2.000 árboles y paciencia de 50 rondas (SUSTITUIDO el mismo día por 4.000 y 200; ver "Búsqueda de hiperparámetros"). Random
Forest no usa parada temprana: sus árboles son independientes.

## Búsqueda de hiperparámetros

**2026-11-28 · Espacios de búsqueda tomados de los autores de FT-Transformer y TabM.**
Misma fuente externa para GBDT y redes, para que ninguna familia salga favorecida
por cómo se eligieron sus rangos. El artículo de TabM no publica los espacios de
los GBDT: reutiliza los del repositorio oficial de TabR (`yandex-research/tabular-dl-tabr`,
`exp/xgboost_/adult/2-tuning.toml` y `exp/lightgbm_/adult/2-tuning.toml`), que son
los que se usan aquí:
- XGBoost: `colsample_bytree` U[0,5; 1], `gamma` {0, logU[0,001; 100]}, `lambda`
  {0, logU[0,1; 10]}, `learning_rate` logU[0,001; 1], `max_depth` entero [3, 14],
  `min_child_weight` logU[0,0001; 100], `subsample` U[0,5; 1].
- LightGBM: `feature_fraction` U[0,5; 1], `lambda_l2` {0, logU[0,1; 10]},
  `learning_rate` logU[0,001; 1], `num_leaves` entero [4, 768],
  `min_sum_hessian_in_leaf` logU[0,0001; 100], `bagging_fraction` U[0,5; 1].

Adaptaciones: (1) se añade el peso de la clase positiva; (2) categóricas nativas
en vez de one-hot, como fija el diseño del TFM; (3) `bagging_freq = 1` en LightGBM,
necesario para que `bagging_fraction` tenga efecto. Pendiente de verificar que el
apéndice del artículo de TabR coincide con esos archivos.

**2026-11-28 · Estudios de Optuna en SQLite, reanudables.** Un archivo por modelo en
`results/optuna/`; al relanzar, la búsqueda continúa hasta completar los intentos
(útil con los límites de sesión de Kaggle). Cada intento guarda el recall, el
AUC-PR, los hiperparámetros y los segundos de entrenamiento. Las pruebas con
submuestra (`--sample-frac`) van a un archivo aparte.

**2026-11-29 · Al reanudar un estudio, el muestreador se siembra con (semilla,
intentos ya hechos).** Comprobado en local con Optuna 5.1.0: un `TPESampler` con la
misma semilla, al reanudar, propone exactamente los mismos valores que en los
primeros intentos (un estudio de 3 + 3 intentos dio la secuencia `0,5488, 0,7152,
0,6028` dos veces). La semilla de reanudación sale de
`np.random.SeedSequence([seed, n_intentos])`: no repite intentos y sigue siendo
reproducible. Un estudio sin cortes no cambia (usa la semilla tal cual).

**2026-11-29 · TPE con 20 intentos aleatorios iniciales** (`n_startup_trials = 20`,
`N_STARTUP_TRIALS` en `src/search.py`), para los 7 modelos. Es el valor de todos los
repositorios de referencia (TabM, MLP y GBDT de TabR); antes se usaba el valor por
defecto de Optuna (10). Con N = 100 quedan 80 intentos guiados. Las pilotos (3 y
5 intentos) fueron enteramente aleatorias con cualquiera de los dos valores.

**2026-11-29 · Orden de la búsqueda de las redes: por semillas.** Con una sola GPU,
las redes van en serie: primero la semilla 0 de MLP, TabM y FT-Transformer; después
la 1 y la 2. Así la comparación principal (semilla 0 de las tres redes) está lista
en un tercio del tiempo. Las otras dos semillas sirven para las curvas.

**2026-11-29 · Los 4 modelos de CPU se buscan en el PC local, no en el Pod.** Se
valoró usar las CPU ociosas del Pod. A la vez que las redes, los tiempos de ambas
familias quedarían contaminados por compartir máquina; después de las redes,
costaría unas 20 h más de Pod. En local los tiempos salen limpios y es gratis. Las
pilotos se guardan aparte, en `results/optuna/pilot/` (local y Pod), y los logs
(`results/logs/`) no se versionan: lo que importa está en los `.db`.

**2026-11-29 · N = 100 intentos por modelo y semilla, para los 7 modelos.** Elegido
con los costes de las pilotos (`docs/costes.md`). Estimación con 3 semillas:
- unas 51 h de RTX 5090 para las tres redes (~71 $), el 80 % de ellas de
  FT-Transformer;
- unas 20 h de CPU local para los otros cuatro modelos.

Es lo que usan los autores de TabM y del MLP en datasets pequeños y el doble de lo
que usan TabM y FT-Transformer en datasets grandes (50). Deja 80-90 intentos guiados
tras la fase aleatoria de TPE. Es la mitad de lo que TabR da a los GBDT (200). Si las
curvas de "mejor resultado frente a número de intentos" no se aplanan, se pueden
añadir intentos a los 7 modelos por igual (la búsqueda es reanudable).

**2026-11-30 · Un archivo SQLite por modelo y semilla** (`<modelo>_seed<semilla>.db`,
`study_path` en `src/search.py`). Sustituye a un archivo por modelo con todas sus
semillas. Motivo: un fallo del volumen de red de RunPod dejó ilegible `tabm.db`, y
con él las semillas 0 y 1 de TabM. Con un archivo por semilla, un daño afecta a una
sola. Los archivos antiguos se separan con `src/split_studies.py`. Los logs del Pod
se añaden (`>>`) en lugar de sobrescribirse, y la salida del bucle va a `loop.log`.

**2026-12-02 · Configuraciones finales: el mejor intento de cada una de las 3
búsquedas.** Cada modelo lleva a la evaluación final 3 configuraciones, una por
semilla de búsqueda, y cada una se entrena con 5 semillas. Se eligió frente a
quedarse solo con la semilla 0 o con el mejor de los 300 intentos porque mide
también cuánto cambia el resultado en test según la búsqueda. Los hiperparámetros
óptimos varían mucho entre semillas (sobre todo `pos_weight` y el tamaño de las
redes) con casi el mismo recall: el óptimo es una meseta. Coste estimado con los
tiempos de esos intentos: unas 3,7 h de GPU (3,1 h de FT-Transformer) y 1,3 h de CPU.

**2026-12-02 · En el contraste entra una configuración por modelo, elegida por
validación.** De las 3 configuraciones de cada modelo se queda la de mejor recall
medio en validación con sus 5 semillas. De cada familia (GBDT: XGBoost o LightGBM;
DL: FT-Transformer o TabM), el modelo con mejor valor de ese mismo criterio. Esa
pareja va al bootstrap pareado sobre el test. Las otras dos configuraciones de cada
modelo se presentan aparte, como medida de la variabilidad por búsqueda. Se
descartó meter las 3 configuraciones en el contraste: es menos habitual y más
difícil de explicar, y aun así había que elegir por validación el modelo de cada
familia.

**2026-12-02 · Energía: CodeCarbon tal cual en cada máquina, como métrica
descriptiva.** Se reporta por componente (CPU, GPU, RAM) y se indica qué es medida y
qué es estimada. En el Pod, la GPU se mide con NVML. En el portátil (Windows 11,
i7-10510U), la CPU también se mide, con los contadores RAPL que expone Windows (esto
corrige la idea inicial de que se estimaría por TDP). La RAM se estima en las dos
máquinas. Ver `docs/fuentes.md`. No entra en el contraste de la hipótesis. Se usa
`OfflineEmissionsTracker` con el país en la configuración, para no hacer llamadas
externas de geolocalización. Se
descartó hacer los modelos de CPU en el Pod: CodeCarbon les atribuiría el consumo en
reposo de la GPU, la CPU podría seguir siendo estimada y los tiempos dejarían de ser
comparables con los de la búsqueda.

**2026-12-02 · La evaluación final guarda los 105 modelos y todas las predicciones**
(7 modelos × 3 configuraciones × 5 semillas). Concreta la entrada del 2026-11-30.
Las redes se guardan con `torch.save` (el módulo completo) y el resto con `joblib`
(`src/evaluate.py`). El preprocesado no se guarda: es determinista y se ajusta con
train en segundos, así que para la inferencia basta con volver a ejecutar `prepare`
sobre el dataset local. Las puntuaciones en validación y test de cada entrenamiento son la base del
bootstrap y de las métricas. Modelos y predicciones quedan fuera de git (~1,5 GB
estimados, casi todo de Random Forest); en el repositorio solo van los resúmenes de
métricas (CSV/JSON). Se eligió frente a guardar solo la configuración elegida porque
el código es más sencillo y cualquier análisis posterior se hace sin reentrenar.
(Predicciones fuera de git: SUSTITUIDO, ver la entrada siguiente.)

**2026-12-11 · Las predicciones de la evaluación final se suben al repositorio**
(`results/final/predictions/`, 105 `.npz`, 173 MB). A raíz de la revisión del
profesor: sin ellas nadie puede rehacer las métricas ni el bootstrap sin reentrenar
los 105 modelos. Decisión del autor: con git, en el propio repositorio. Se
descartaron una *release* de GitHub (repositorio más ligero, pero un paso más para
el lector) y Zenodo (DOI citable, más preparación y no se puede retirar). Se guardan
con la precisión original: reducirla podría cambiar empates en los umbrales. No
contienen datos de BAF, solo puntuaciones; para recalcular hace falta además el
dataset (etiquetas). Los modelos siguen fuera de git (638 MB, casi todo Random Forest).

**2026-12-02 · Semillas de los entrenamientos finales: 100-104**, ninguna usada en la
búsqueda. En la búsqueda, la semilla del estudio era también la de entrenamiento, así
que con 0-4 una de las 5 versiones repetiría el intento ganador, con su valor de
validación optimista (maldición del ganador), y ese sesgo entraría en la elección
por validación.

**2026-12-02 · Las 5 semillas de entrenamiento entran en el bootstrap por la media.**
En cada remuestreo de las filas del test (los mismos índices para los dos modelos)
se calcula el recall de cada una de las 5 versiones de cada modelo, cada una con su
umbral fijado en validación. Se promedian y se restan los promedios. Así se estima
el rendimiento de un modelo entrenado típico, que es lo que plantea la hipótesis. El
intervalo recoge la incertidumbre de la muestra de test; la variabilidad entre
semillas se reporta aparte (media y desviación típica). Se descartó promediar las
puntuaciones en un ensemble, porque cambiaría el modelo evaluado y favorecería de
forma desigual a las familias (TabM ya es un ensemble). El bootstrap jerárquico, que
remuestrea también las semillas, queda como posible comprobación de robustez si la
diferencia sale cerca del límite.

**2026-12-03 · Se descarta la ampliación a las variantes de BAF (OS5).** Decisión
del autor, por falta de tiempo; es el punto de decisión previsto en la planificación
para el 6 de diciembre. Se valoraron: (B) reentrenar las configuraciones de Base en
las variantes IV y V (de 20 min a 5 h de GPU) y (D) aplicar los modelos de Base al
test de cada variante (sin coste, pero responde a otra pregunta). Queda como trabajo
futuro. El tratamiento de categorías no vistas en train sigue en el código, aunque
en Base no hace falta.

**2026-12-03 · Bootstrap con 10.000 remuestreos y semilla 0** (`src/analyze.py`).
Cada remuestreo sortea con reemplazo tantas filas del test como tiene (fraudes y
legítimos juntos, sin estratificar), las mismas para los dos modelos. El IC 95 % son
los percentiles 2,5 y 97,5 de las diferencias. El número de remuestreos solo fija
la precisión con que se estiman los extremos del intervalo, no su anchura. Con
10.000, el error de Monte Carlo de cada extremo es de ~0,027 desviaciones típicas
de la diferencia, muy por debajo de un fraude en test. Tarda ~1 min (5 s por 1.000,
medido en el portátil). Se descartó 1.000 (el mínimo habitual; si el límite inferior
queda cerca de 0, su error podría cambiar la conclusión) y 100.000 (~9 min sin
ganancia que importe).

**2026-12-05 · Análisis de sensibilidad: el contraste con el umbral fijado sobre el
propio test** (`src/analyze.py`, clave `sensitivity_own_threshold` de
`contrast.json`). Decidido DESPUÉS de ver el test, y así se declara en la memoria;
no cambia el veredicto de la hipótesis, que sigue siendo el del umbral de
validación. Motivo: con el umbral de validación, TabM llega a un FPR real del
6,27 % en test y LightGBM al 5,97 %; parte de la ventaja en recall podría venir de
aceptar más falsos positivos y no de ordenar mejor. Fijando el umbral en el test
ambos tienen exactamente un 5 % de FPR. El umbral se recalcula en cada remuestreo
(depende de la muestra), con los mismos remuestreos y la misma semilla que el
contraste principal. Se descartó dar solo los valores puntuales: dejaba sin
respuesta la objeción más obvia al resultado.

**2026-12-11 · Análisis de robustez: IC que incluye el umbral y las semillas**
(`src/analyze.py`, clave `robustness` de `contrast.json`). A raíz de la revisión
del profesor: el IC principal solo recoge la variabilidad de las filas del test y
deja fuera la del umbral (estimado con un solo mes de validación), la de las
semillas de entrenamiento y la de la búsqueda. En cada remuestreo se sortean,
además de las filas del test (las mismas que en el contraste principal), las de
validación (compartidas por los dos modelos, recalculando el umbral de cada
entrenamiento con la misma regla) y las 5 semillas de cada modelo con reemplazo
(por separado en cada modelo). La búsqueda queda fuera (solo 3 configuraciones) y
se declara como limitación. Con 5 semillas, el bootstrap infravalora algo su
variabilidad (factor (n-1)/n = 0,8 en la varianza). Decidido DESPUÉS de ver el test:
se presenta como análisis de robustez y no cambia el veredicto preregistrado. Se
descartaron declararlo solo como limitación (dejaba abierta la duda) y remuestrear
solo validación (dejaba fuera las semillas, que el profesor cita expresamente).

**2026-12-11 · Análisis operativo: presupuesto de revisiones y coste esperado**
(`src/analyze.py`, `results/final/operations.csv`). Propuesta del profesor, aceptada
por el autor. Para la configuración elegida de cada modelo y con el umbral de
validación: alertas por cada 10.000 solicitudes (previstas con la tasa de validación
y reales en test), aumento de los falsos positivos sobre lo previsto (FPR test / FPR
validación - 1), fraudes detectados y no detectados, y coste esperado por cada 10.000
solicitudes con r = coste de un fraude no detectado / coste de una falsa alarma en
{10, 25, 50, 100} (rango orientativo elegido por Claude, sin fuente; el cociente real
depende de cada entidad). Es descriptivo, decidido después de ver el test, y no toca
el veredicto. Se descartó la importancia de variables (SHAP en LightGBM, permutación
en TabM), también propuesta por el profesor: queda como trabajo futuro, coherente con
el descarte de T9.2.

**2026-12-02 · Se confirma N = 100: no se añaden intentos.** Las curvas
(`figures/search_curves.png`) se aplanan. Entre el intento 50 y el 100, la media de
las 3 semillas sube 0,0005-0,0026 según el modelo (de 1 a 4 fraudes de unos 1.400
en validación), menos que la diferencia entre semillas al llegar a 100 (hasta 0,008
en XGBoost). Pasar a N = 150 costaría unas 32 h de GPU (~45 $) y unas 14 h de CPU,
para una ganancia esperada de en torno a un fraude.

**2026-12-02 · Curvas de "mejor resultado frente a número de intentos": una sola
figura con los 7 modelos** (`figures/search_curves.png`, `src/figures.py`). Por
modelo, la media de las 3 semillas (línea) y el rango entre la peor y la mejor
(banda). Se eligió frente a 7 paneles porque una figura muestra a la vez si las
curvas se aplanan y que los cinco modelos principales se solapan dentro del ruido
de la búsqueda. Las referencias van en gris. Los cuatro colores de bajo contraste
obligan a acompañarla de la tabla de valores.

**2026-11-30 · Recuperación tras el fallo del volumen de red** (detalle en
`docs/fuentes.md`, sección RunPod):
- **TabM, semillas 0 y 1:** se repiten desde cero. `tabm.db` no se puede leer ni
  descargar. No se borra, por si RunPod lo recupera. Con la misma semilla y la GPU
  determinista, la semilla 0 debería reproducir los mismos intentos. El log de la
  semilla 0 sí se puede leer y sirve para comprobarlo.
- **FT-Transformer, semilla 0:** recuperada entera (100 intentos, mejor 0,5571 en el
  intento 67). El archivo quedó truncado: la cabecera dice 79 páginas y tiene 78. Se
  completa una copia con una página de ceros, Optuna la lee entera y se copia a un
  archivo nuevo y sano (`PRAGMA integrity_check` = ok).
- **FT-Transformer, semilla 1:** había empezado (2 intentos completos, 14:30-14:42
  UTC), pero sus parámetros estaban en la página perdida. Se descarta y se repite
  desde cero.
- **MLP:** `mlp.db` está sano (semillas 0 y 1 completas; de la semilla 2, 76 intentos
  completos). Se separa por semillas y la 2 continúa donde se quedó.

**2026-11-28 · GBDT: máximo de 4.000 árboles y paciencia de 200 rondas (SUSTITUIDA por la entrada siguiente)**
(`src/models/common.py`). Sustituye a 2.000 y 50. Son los valores de la fuente de
los espacios de búsqueda: su rango de tasa de aprendizaje baja hasta 0,001 y con
un tope de 2.000 árboles esos intentos no convergerían, lo que perjudicaría a los
GBDT. Coste medido en local (8 núcleos, Base completo): XGBoost 0,16-0,46 s por
ronda según la profundidad; LightGBM 0,08-0,17 s según el número de hojas.

**2026-11-28 · GBDT: máximo de 3.000 árboles, paciencia de 100 rondas y tasa de
aprendizaje mínima de 0,003.** Punto medio, elegido por el autor por coste, entre
la configuración inicial (2.000 y 50) y la de la fuente (4.000 y 200): con la de
la fuente la búsqueda de los dos GBDT se estimaba en unas 70 h en local con 100
intentos y 3 semillas. Al bajar el tope de árboles se sube el mínimo de la tasa de
aprendizaje de 0,001 a 0,003 (media geométrica de 0,001 y 0,01, porque el rango es
logarítmico), para que los intentos de tasa baja puedan converger. Es una
desviación respecto a la fuente y hay que declararla en la memoria. El resto de
rangos no cambia.

**2026-11-28 · Peso de la clase positiva: log-uniforme entre 1 y 100, igual para los
7 modelos.** Va desde no ponderar (1) hasta equilibrar las clases (~99 legítimos
por fraude en train). La escala logarítmica explora igual cada orden de magnitud.
Si en la piloto los mejores intentos se pegan a 100, se revisará el límite.

**2026-11-28 · Regresión logística y Random Forest: rangos propios.** La fuente de
los espacios no incluye estos modelos y no entran en el contraste. Rangos
estándar: logística, `C` logU[1e-4; 100]; Random Forest, `min_samples_leaf`
entero log [1, 200] y `max_features` U[0,1; 0,6], con 100 árboles fijos (más
árboles no sobreajustan, solo cuestan tiempo). (Número de árboles SUSTITUIDO: ver la entrada siguiente.) Más el peso de la clase positiva.

**2026-11-28 · Random Forest: 50 árboles en lugar de 100.** En la prueba piloto
(5 intentos, Base completo) tardaba 223 s por intento: unas 19 h para N = 100 y 3
semillas, más que cualquier GBDT siendo solo un modelo de referencia. Con 50
árboles el coste se reduce a la mitad. A cambio, las puntuaciones son algo más
ruidosas, lo que puede costar unas milésimas de recall. Se descartaron submuestrear
filas por árbol (`max_samples`) y recortar `min_samples_leaf`. En la memoria, su
resultado se presenta como un límite inferior de lo que daría con más árboles
(observación del profesor, 2026-12-11).

**2026-11-28 · MLP y TabM: categóricas en one-hot dentro del modelo.** El paquete
oficial `tabm` (0.0.3) codifica las categóricas con one-hot internamente, no con
embeddings explícitos. Para usar TabM tal cual lo publican sus autores, y que el
MLP reciba el mismo tratamiento, el MLP hace lo mismo. Un one-hot seguido de una
capa lineal equivale a un embedding aprendido (cada categoría selecciona una
columna de pesos), así que la red sigue aprendiendo la representación; con 3-8
categorías por variable no se pierde capacidad. FT-Transformer usa los embeddings
de su implementación oficial. `prepare_nn` ya da lo que espera TabM: índices
0..k y cardinalidades (el 0 de "desconocida" es una categoría más).

**2026-11-28 · MLP: implementación propia en PyTorch.** No entra en el contraste y
es una arquitectura trivial; se escribe a mano por transparencia. Comparte
entradas y bucle de entrenamiento con TabM.

**2026-11-28 · Redes: indicadores de ausencia y binarias pasan a X_cat.** Sustituye
la composición de X_num del 2026-11-28. Como en el código oficial de TabM
(`paper/bin/model.py`), las variables 0/1 van con las categóricas (one-hot) y no
pasan por los embeddings de numéricas. X_num queda con las 18 continuas; X_cat
con 5 categóricas + 6 indicadores + 6 binarias (cardinalidad 2).

**2026-11-28 · TabM y MLP con embeddings lineales por tramos** (`PiecewiseLinearEmbeddings`
de `rtdl_num_embeddings`, versión "B", sin ReLU final, como el código oficial).
Es la versión con la que los autores obtienen el mejor rendimiento: la hipótesis
compara cada contendiente en su mejor versión oficial. Los intervalos se calculan
con los cuantiles de train (sin árboles), como en sus configuraciones.

**2026-11-28 · Entrenamiento de las redes: configuración oficial de TabM**
(`paper/exp/*-piecewiselinear/covtype2/0-tuning.toml`): AdamW, lotes de 1.024,
recorte del gradiente a norma 1, épocas sin límite y paciencia de 16 épocas,
entropía cruzada con dos salidas, sin programación de la tasa de aprendizaje y
sin weight decay en sesgos ni embeddings. Se toma covtype2 por ser el dataset de
tamaño más parecido a BAF (en adult, de 48.000 filas, usan lotes de 256). La
parada temprana vigila el AUC-PR de validación (ellos, su métrica de cada
dataset), como los GBDT. Sin precisión mixta por ahora (solo afecta a la GPU).

**2026-11-28 · Espacio de búsqueda del MLP: `mlp-piecewiselinear` de covtype2.**
`lr` logU[3e-5; 1e-3], `weight_decay` {0, logU[1e-4; 0,1]}, `n_blocks` entero
[1, 5], `d_block` entero [64, 1024] de 16 en 16, `dropout` {0, U[0; 0,5]},
`d_embedding` entero [8, 32] de 4 en 4, `n_bins` entero [2, 128]. Más el peso de
la clase positiva.

**2026-11-28 · TabM: paquete oficial `tabm` 0.0.3, versión `arch_type = "tabm"`
con k = 32**, espacio de búsqueda de `tabm-piecewiselinear` (covtype2) más el peso
de la clase positiva: `lr` logU[1e-4; 3e-3], `n_blocks` entero [1, 4]; el resto,
igual que el MLP. Entrenamiento como el oficial: lotes independientes por
submodelo, pérdida media de los k submodelos y predicción como media de sus
probabilidades. Ver `docs/fuentes.md`.

**2026-11-28 · Redes: grupos de weight decay exactamente como el código oficial.**
Sustituye a la versión inicial del MLP, que quitaba el weight decay a todo el
módulo de embeddings. El oficial solo lo quita a los sesgos y al `linear0` de
los embeddings por tramos; la parte por tramos sí lo lleva.

Coste medido en local (CPU de 8 núcleos, Base completo, configuración por
defecto: 2 bloques de 256): 764 s por época. Con decenas de épocas por intento,
TabM solo es viable en GPU. El MLP, con 3 bloques de 256: 32 s por época.

**2026-11-28 · Redes: lotes por indexación directa, sin DataLoader.** Los datos
caben en memoria (y en la GPU); indexar los tensores es más rápido y permite los
lotes independientes de cada submodelo de TabM. Es lo que hace el código oficial.

**2026-11-28 · FT-Transformer: paquete oficial `rtdl_revisiting_models` 0.0.2 y
configuración del repositorio original del artículo** (covtype completo, ~580.000
filas; se descarta la del repositorio de TabR, pensada para la versión reducida
de covtype con lotes de 256). Fijos: 8 cabezas, ReGLU con red interna de 4/3,
`residual_dropout` 0, lotes de 1.024 (igual que MLP y TabM), paciencia 16.
Buscados: `n_blocks` entero [1, 6]; `d_block` (`d_token`) entero [64, 512] de 8 en
8; `attention_dropout` y `ffn_dropout` U[0; 0,5]; `lr` logU[3e-5; 3e-4];
`weight_decay` logU[1e-6; 1e-3]. Más el peso de la clase positiva.

Respecto al código original: (1) sin recorte de gradiente, como el original
(MLP y TabM sí lo usan, como el suyo); (2) grupos de weight decay del paquete
oficial; (3) entropía cruzada con dos salidas en vez de BCE con una, por usar el
bucle común: con dos clases son equivalentes (el softmax de dos logits es la
sigmoide de su diferencia); (4) mismo preprocesado que las otras redes
(`prepare_nn`): cuantiles sin el ruido de su `lib/data.py`, y binarias e
indicadores de ausencia como categóricas con embedding.

## Kaggle

**2026-11-28 · PyTorch: el preinstalado en Kaggle, con su versión registrada.**
`requirements.txt` ya no incluye `torch`: en local se instala desde
`requirements-dev.txt` (2.15.0, CPU) y en Kaggle se usa el suyo, compilado para
su GPU y su CUDA. Reinstalarlo supondría más de 2 GB por sesión y el riesgo de
romper el acceso a la GPU. Cada intento de la búsqueda guarda las versiones de
Python, PyTorch y CUDA, la GPU y el sistema operativo (`environment` en SQLite).
Los resultados de las redes salen todos de Kaggle. (SUSTITUIDO el 2026-11-29: las
redes pasan a RunPod; ver la entrada "Plataforma de GPU: RunPod".)

**2026-11-28 · Rutas de Kaggle en `configs/kaggle.yaml`.** Dataset en
`/kaggle/input/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022` y
resultados en `/kaggle/working/results`.

**2026-11-28 · Python: 3.12 en local y 3.13 en Kaggle.** Kaggle usa ahora Python
3.13, así que `requires-python` pasa a `>=3.12,<3.14` (con `<3.13`, `pip install -e .`
fallaba en Kaggle). El entorno local no cambia. Las dependencias admiten las dos
versiones (`tabm` y los paquetes `rtdl_*` piden `torch>=1.12,<3`, compatible con
el 2.11 de Kaggle). Los tests se ejecutan en 3.12; la primera ejecución en Kaggle
lo comprueba en 3.13. La versión de cada intento queda registrada.

**2026-11-29 · GPU: piloto de las redes en Kaggle; la plataforma de la búsqueda
completa se decide con sus tiempos.** La cuota gratuita (30 h/semana de T4)
probablemente no basta para la búsqueda completa de las tres redes; el autor
está dispuesto a pagar (alternativas valoradas: RunPod/Vast.ai, Colab, AWS; precios
en `docs/fuentes.md`). Condición: las tres redes deben ejecutarse en el mismo
tipo de GPU, para que sus costes sean comparables en la memoria.

**2026-11-29 · Piloto de las redes: 3 intentos por red, semilla 0, en una sola T4 y
en serie** (MLP, TabM, FT-Transformer). Prima una medición limpia del coste por
intento, sin interferencias entre procesos, para poder extrapolarla a otra GPU si
la búsqueda completa se hace en otra plataforma.

**2026-11-29 · FT-Transformer evalúa en lotes de 8.192 filas** (el `eval_batch_size`
de su código original), en vez de los 32.768 del de TabM. En la piloto, un
FT-Transformer de 4 bloques de 312 agotó la memoria de la T4 (15 GB) al evaluar
validación con 32.768. No cambia los resultados, solo la memoria.

**2026-11-29 · Los intentos fallidos se repiten al relanzar la búsqueda.** Solo
cuentan los intentos completados para alcanzar N. Antes, uno fallido (p. ej. sin
memoria en la GPU) contaba como hecho.

**2026-11-29 · Plataforma de GPU: RunPod para las tres redes** (piloto y búsqueda
completa). Kaggle no sirve para ejecuciones largas: la sesión interactiva se cortó
por inactividad tras más de una hora con un intento de FT-Transformer, y la
ejecución en segundo plano se quedó en cola sin arrancar (35 min la primera vez y
dos horas la segunda, ambas canceladas). RunPod
permite elegir el modelo exacto de GPU (condición de la entrada anterior), no
tiene colas ni cortes por inactividad y cobra por segundo. Descartados: Vast.ai
(fiabilidad variable entre proveedores), Colab (no garantiza el tipo de GPU) y AWS
(la cuota de GPU de una cuenta nueva es 0 y la aprobación tiene un plazo
desconocido; ver `docs/fuentes.md`). La piloto de MLP y TabM en la T4 de Kaggle se
conserva como referencia, pero se repite en RunPod para que las tres redes se
midan en la misma GPU.

**2026-11-29 · GPU: RTX 4090 (24 GB) para las tres redes.** (SUSTITUIDA el mismo
día por la RTX 5090: ver la entrada siguiente.) Se entrena en FP32,
sin precisión reducida. En FP32, la 4090 es probablemente la más rápida por dólar
de las que ofrece RunPod; la A100 solo destaca en TF32 o bf16. 24 GB sobran para
nuestros modelos y datos. RunPod no ofrece la T4 de Kaggle. Se comprueba en la
piloto (una época de cada red): si no rinde lo esperado, se cambia antes de lanzar
la búsqueda completa. Precios en `docs/fuentes.md`.

**2026-11-29 · GPU: RTX 5090 (32 GB) para las tres redes.** En el centro de datos
del volumen de red (EU-CZ-1), la 4090 y después la RTX PRO 4500 dejaron de estar
disponibles en cuestión de minutos. El autor eligió la 5090 (1,39 $/h en Secure
Cloud): disponible, sin límite de presupuesto, y la más rápida de su gama en FP32.
Se comprueba en la piloto.

**2026-11-29 · RunPod: Secure Cloud con volumen de red.** Cuesta 2,6 veces más que
Community Cloud (0,89 $/h frente a 0,34 $/h con la 4090), a cambio de más
fiabilidad (centros de datos profesionales). Además, el volumen de red solo existe
en Secure Cloud: el dataset y los `.db` viven en él (`/workspace`,
`configs/runpod.yaml`) y sobreviven aunque se borre el Pod. Como cada Pod puede
tener una CPU distinta, cada intento guarda también el modelo de CPU (`cpu` en
`environment`).

## Análisis exploratorio

**2026-10-19 · PSI programado a mano**, sin librería externa. Variables con 20
valores distintos o menos: un tramo por valor; continuas: deciles de train. La
versión inicial, con deciles para todo, daba PSI = 0 en todas las binarias.

**2026-11-02 · Las decisiones de preprocesado se apoyan en train y val, no en
test.** El test se reserva para la evaluación final.

## Evaluación

**2026-11-28 · Umbral al 5 % de FPR: se replica el código oficial de BAF.** El
umbral cuyo FPR es el mayor estrictamente por debajo del 5 %; con empates, el
menor umbral (más recall). Comparable con el paper y nunca supera el presupuesto
de FPR. Convención: puntuación >= umbral es fraude. Se usa `roc_curve` con
`drop_intermediate=False` para no perder escalones. Ver `threshold_at_fpr` en
`src/metrics.py`.

**2026-11-28 · AUC-PR como average precision** (`average_precision_score`), sin
interpolar. La regla del trapecio es optimista en el espacio precisión-recall,
más aún con un ~1 % de positivos (Davis y Goadrich, 2006). En la memoria hay que
indicar que "AUC-PR" se calcula así.

**2026-11-28 · Brier sobre probabilidades calibradas con validación.** La
ponderación de la clase positiva infla las probabilidades, y el peso es un
hiperparámetro: el Brier de la salida directa compararía pesos, no modelos. La
calibración se ajusta con el mes 5 y se aplica al test. Recall y AUC-PR se siguen
calculando con las puntuaciones originales.

**2026-11-28 · Calibración con Platt scaling sobre el logit.** Regresión logística
sin regularizar de una variable (2 parámetros), igual para los 7 modelos. Corrige
el desplazamiento del logit que causa el peso de la clase positiva y apenas puede
sobreajustarse con ~1.400 fraudes en validación; la isotónica sí. Las puntuaciones
se recortan a [1e-6, 1 - 1e-6] antes del logit (Random Forest da 0 y 1 exactos).
Limitación: la tasa de fraude sube en test, así que las probabilidades calibradas
quedan algo bajas; afecta por igual a todos los modelos.

**2026-11-30 · La evaluación final guarda los modelos entrenados.** Así el autor
puede hacer inferencia en local (CPU) y, si conviene, una demo en la defensa. La
búsqueda solo guarda hiperparámetros y resultados. Redes: pesos con `torch.save` y
carga en CPU con `map_location="cpu"`. Hay que guardar también el preprocesado
ajustado en train. Las cifras del TFM salen de la ejecución final, no de la
inferencia local, porque CPU y GPU no dan resultados idénticos al último decimal.
Formato y qué se guarda exactamente: pendiente de decidir al escribir ese script.

**2026-12-20 · Calibración: log-loss antes y después de Platt y diagrama de
fiabilidad** (a raíz de la segunda revisión del profesor; opción B del autor). El
Brier tras Platt mide la calidad de las probabilidades tras una recalibración común
("calibrabilidad"), no la calibración original de cada familia: el OS2 se reformula
así en la memoria. Se añaden la log-loss tras Platt y la de la salida directa
(`test_log_loss`, `test_log_loss_raw`), que muestra cuánto deforma las
probabilidades el peso de la clase positiva, y un diagrama de fiabilidad en test de
los cuatro contendientes, sin y con Platt (`figures/reliability.png`, tramos de
igual número de filas, 5 semillas juntas). Se descartaron: solo reformular (no
responde a la petición de otra medida) y medir solo la salida directa (compararía
sobre todo el peso elegido por la búsqueda).

**2026-12-20 · IC de la diferencia de FPR y del cociente de FPR por edad** (petición
de la segunda revisión del profesor; análisis posteriores, no cambian el veredicto).
Diferencia de FPR real en test (TabM − LightGBM, umbral de validación): mismo
bootstrap pareado que el contraste, sobre los legítimos y con la misma semilla.
Cociente de FPR por edad: IC 95 % por bootstrap de las filas del test para la
configuración elegida de cada modelo, con el cociente promediado entre sus 5
semillas en cada remuestreo. Ambos en `contrast.json` (`fpr_difference`,
`fpr_ratio_age`).

**2026-12-20 · Figuras de resultados** (petición de la segunda revisión del
profesor; opción C del autor). Además del diagrama de fiabilidad: (1) la figura de
curvas de búsqueda pasa a dos paneles, con una ampliación de los cinco modelos más
fuertes desde el intento 10; (2) curva ROC en test ampliada alrededor del 5 % de FPR
(media de las 5 semillas) con dos puntos por contendiente: umbral fijado en test y
umbral de validación (`figures/operating_points.png`); (3) gráfico de los tres IC de
la Tabla 12 frente al 0 (`figures/contrast_intervals.png`), que duplica la tabla
pero sirve también para la presentación. En la Figura 2, "Test usado una sola vez"
pasa a "Test: fuera de la selección", porque los análisis posteriores vuelven a usar
las predicciones del test.

**2026-12-20 · Gantt rehecho con código** (`plot_gantt` en `src/figures.py`,
`figures/gantt.png`; opción B del autor). El anterior no se leía en una página
vertical (20 filas y 4 columnas de texto, letra de ~6 pt) y no tenía código en el
repositorio. El nuevo quita las columnas de dependencias y horas (están en la
Tabla 1), colorea cada tarea por módulo y marca cada entrega con un rombo al final
de la tarea que la cierra. Mismas fechas que la planificación oficial.

**2026-12-20 · Fuera las referencias a Kaggle como entorno de ejecución** (petición
de la segunda revisión del profesor; opción A del autor). Se borran
`configs/kaggle.yaml` y `scripts/kaggle_launcher.md` y se actualizan los
comentarios de requisitos, `pyproject.toml`, `nn_training.py`, `train.py` y el
README. Se mantienen Kaggle como página oficial de descarga del dataset y el
historial de `docs/` (por qué se descartó Kaggle; sección 3.7 de la memoria). La
línea `CLAUDE.md` pasa del `.gitignore` a `.git/info/exclude` (local).

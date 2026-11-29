# Fuentes verificadas

Información sacada de los repositorios y paquetes oficiales de los autores, con
su origen, para poder justificar cada configuración en la memoria. Las decisiones
que se toman a partir de aquí están en `docs/decisiones.md`.

Regla: solo se apunta lo leído en la fuente (archivo de configuración, código o
README), nunca de memoria. Lo que no se ha podido verificar se marca como tal.

## Espacios de búsqueda de XGBoost y LightGBM (TabR)

El artículo de TabM (Gorishniy et al., 2024, arXiv 2410.24210, apéndice D.17) no
publica espacios para los GBDT: dice que reutiliza los resultados del repositorio
oficial de TabR (Gorishniy et al., arXiv 2307.14338).

Repositorio: `https://github.com/yandex-research/tabular-dl-tabr`. Consultado el
2026-11-28. Archivos (dataset `adult`):
- `exp/xgboost_/adult/2-tuning.toml`
- `exp/lightgbm_/adult/2-tuning.toml`

Comunes: `n_trials = 200`, `n_startup_trials = 20`, `cat_policy = "one-hot"`,
`early_stopping_rounds = 200`, `n_estimators = 4000`.

XGBoost. Fijos: `booster = "gbtree"`, `tree_method = "gpu_hist"`. Buscados:

| Hiperparámetro | Distribución | Rango |
|---|---|---|
| `colsample_bytree` | uniforme | [0,5; 1] |
| `gamma` | ?loguniforme | {0} ∪ [0,001; 100] |
| `lambda` | ?loguniforme | {0} ∪ [0,1; 10] |
| `learning_rate` | loguniforme | [0,001; 1] |
| `max_depth` | entero | [3, 14] |
| `min_child_weight` | loguniforme | [0,0001; 100] |
| `subsample` | uniforme | [0,5; 1] |

LightGBM. Buscados:

| Hiperparámetro | Distribución | Rango |
|---|---|---|
| `feature_fraction` | uniforme | [0,5; 1] |
| `lambda_l2` | ?loguniforme | {0} ∪ [0,1; 10] |
| `learning_rate` | loguniforme | [0,001; 1] |
| `num_leaves` | entero | [4, 768] |
| `min_sum_hessian_in_leaf` | loguniforme | [0,0001; 100] |
| `bagging_fraction` | uniforme | [0,5; 1] |

`?loguniforme` / `?uniforme`: o vale 0, o toma un valor de la distribución
(interpretación de la notación de sus archivos; el prefijo `?` no se define en ellos).

Sin verificar: que el apéndice del artículo de TabR coincida con estos archivos.

## TabM y MLP: configuración (repositorio de TabM)

Repositorio: `https://github.com/yandex-research/tabm` (licencia Apache-2.0).
Consultado el 2026-11-28. Las configuraciones están en `paper/exp/<modelo>/<dataset>/0-tuning.toml`.
Carpetas relevantes: `tabm`, `tabm-piecewiselinear`, `mlp`, `mlp-piecewiselinear`.

### Ajustes de entrenamiento

| Ajuste | `adult` (48.000 filas) | `higgs-small` | `covtype2` |
|---|---|---|---|
| `batch_size` | 256 | 512 | 1.024 |
| `patience` (épocas) | 16 | 16 | 16 |
| `n_trials` (TabM) | 100 | 100 | 50 |
| `n_trials` (MLP) | 100 | — | 100 |

Comunes: `n_epochs = -1` (sin límite, hasta la parada temprana),
`gradient_clipping_norm = 1.0`, `amp = true`, optimizador `AdamW`,
`num_policy = "noisy-quantile"`, `cat_policy = "ordinal"`, `n_startup_trials = 20`.
El README dice que usaron TPE (Optuna) con 100 intentos en los datasets pequeños
y 50 en los grandes.

### Espacios `covtype2` (con embeddings lineales por tramos)

| Hiperparámetro | `mlp-piecewiselinear` | `tabm-piecewiselinear` |
|---|---|---|
| `lr` | logU [3e-5; 1e-3] | logU [1e-4; 3e-3] |
| `weight_decay` | {0} ∪ logU [1e-4; 0,1] | {0} ∪ logU [1e-4; 0,1] |
| `n_blocks` | entero [1, 5] | entero [1, 4] |
| `d_block` | entero [64, 1024], paso 16 | entero [64, 1024], paso 16 |
| `dropout` | {0} ∪ U [0; 0,5] | {0} ∪ U [0; 0,5] |
| `d_embedding` | entero [8, 32], paso 4 | entero [8, 32], paso 4 |
| `n_bins` | entero [2, 128] | entero [2, 128] |
| fijos | `arch_type = "plain"` | `arch_type = "tabm"`, `k = 32`, `share_training_batches = false` |

Sin embeddings (`adult`): MLP con `n_blocks` [1, 6] y TabM con `n_blocks` [1, 5];
el resto igual.

### Código (`paper/bin/model.py`, `paper/lib/deep.py`, `paper/lib/data.py`)

- **Binarias:** se convierten en categóricas (`x_cat`) antes de crear el modelo; se
  descartan las que tienen un único valor en train. No pasan por los embeddings
  de numéricas.
- **Categóricas:** codificación ordinal ajustada con train (las no vistas van a
  `max + 1`) y one-hot dentro del modelo (`OneHotEncoding0d`).
- **Numéricas (`noisy-quantile`):** `QuantileTransformer` con
  `n_quantiles = max(min(n_train // 30, 1000), 10)`, `output_distribution = "normal"`,
  `subsample = 1_000_000_000`. Antes de ajustar se suma ruido normal de desviación
  1e-5 a train (no a val ni test).
- **Intervalos de los embeddings:** `rtdl_num_embeddings.compute_bins(X_num_train, n_bins=...)`,
  solo con las numéricas de train y sin árboles (sin `tree_kwargs` ni `y`).
- **Embeddings:** su envoltorio de `PiecewiseLinearEmbeddings` usa por defecto
  `activation = False` y `version = "B"`; las configuraciones no lo cambian.
- **Arquitectura `plain` (MLP):** embeddings de numéricas → aplanar y concatenar con
  el one-hot → bloques `Linear → ReLU → Dropout` → `Linear(d_block, d_out)`. Sin
  capas de normalización.
- **Pérdida:** entropía cruzada con `d_out = número de clases` (2 en binaria); la
  predicción es el softmax y se toma la columna de la clase positiva.
- **Optimizador:** `AdamW`. Sin programación de la tasa de aprendizaje ni
  calentamiento. Grupos de weight decay (`make_parameter_groups` y
  `default_zero_weight_decay_condition` en `paper/lib/deep.py`): weight decay 0
  para todo parámetro cuyo nombre acabe en `bias` y para los parámetros de los
  módulos `nn.BatchNorm1d`, `nn.LayerNorm`, `nn.InstanceNorm1d`,
  `rtdl_revisiting_models.LinearEmbeddings`, `rtdl_num_embeddings.LinearEmbeddings`,
  `rtdl_num_embeddings.LinearReLUEmbeddings` y `rtdl_num_embeddings._Periodic`
  (incluidos sus submódulos). `PiecewiseLinearEmbeddings` no está en la lista:
  solo queda sin decay su submódulo `linear0` (un `LinearEmbeddings`, en la
  versión "B"); su parte por tramos sí lleva weight decay. Los adaptadores de
  TabM (`r`, `s`) tampoco están en la lista.
- **Lotes de TabM con `share_training_batches = false`:** en cada época,
  `torch.rand((k, n_train)).argsort(dim=1)` da k permutaciones independientes de
  train, que se cortan en trozos de `batch_size`; cada submodelo ve las filas en
  su propio orden. La entrada del modelo tiene forma (b, k, variables).
- **Pérdida de TabM:** la salida (b, k, 2) se aplana a (b·k, 2) y se calcula la
  entropía cruzada media sobre todas las filas: cada submodelo se entrena por su
  cuenta. El README: "the mean loss must be optimized, not the loss of the mean
  prediction".
- **Predicción de TabM:** softmax de cada submodelo y media de las k
  probabilidades (no de los logits). El README: "on classification tasks,
  probabilities should usually be averaged, not logits". La parada temprana
  usa esa predicción media.
- **Selección de cabezas:** tras entrenar, el código genera además variantes con
  la mejor cabeza o un subconjunto de cabezas (`head_selection`), pero los
  resultados principales usan la media de las k.
- **Parada temprana:** `delu.tools.EarlyStopping(patience, mode='max')` sobre la
  métrica de validación de cada época; se conserva la mejor época.
- **Lote de evaluación:** 32.768 (2.048 con `torch.compile`).

Contradicción sin resolver: las configuraciones ponen `amp = true`, pero un
comentario de `model.py` dice que las referencias se ejecutaron sin AMP ni
`torch.compile`. En el código, AMP (bf16) solo se activa si hay GPU compatible.

### README del paquete

- Versión por defecto: `arch_type = "tabm"` ("by default, use TabM").
- "El mejor rendimiento se suele conseguir con embeddings más avanzados, como
  PiecewiseLinearEmbeddings y PeriodicEmbeddings."
- Optimizador por defecto (parafraseado del README, no literal): AdamW con
  `lr = 0.002` y `weight_decay = 0.0003`.

## Paquete `tabm` 0.0.3 (código instalado)

Leído en `.venv/Lib/site-packages/tabm.py` el 2026-11-28.

- `TabM.__init__`: las categóricas se codifican con one-hot dentro del modelo
  (`_OneHotEncoding`); el docstring lo dice: "The categorical features are encoded
  with the one-hot encoding". Esperan índices en `range(0, cardinalidad)`.
- `TabM.make`: valores por defecto `n_blocks = 2` con embeddings de numéricas (3
  sin ellos), `d_block = 512`, `dropout = 0.1`, `k = 32`, `arch_type = "tabm"`.
- Con `PiecewiseLinearEmbeddings` exige `version = "B"`.
- Salida: `(batch, k, d_out)`, una predicción por cada uno de los k submodelos.

## Paquete `rtdl_num_embeddings` 0.0.12 (código instalado)

- `compute_bins(X, n_bins=48, tree_kwargs=None, y=None, ...)`: X debe ser un
  tensor sin NaN y sin columnas constantes.
- `PiecewiseLinearEmbeddings(bins, d_embedding, *, activation, version)`: con
  `version = "B"` empieza comportándose como un embedding lineal y aprende la
  parte por tramos durante el entrenamiento.

## FT-Transformer

### Paquete `rtdl_revisiting_models` 0.0.2 (código instalado)

Leído en `.venv/Lib/site-packages/rtdl_revisiting_models.py` el 2026-11-28.

- `FTTransformer(n_cont_features, cat_cardinalities, **backbone_kwargs)`. Cada
  variable es un token: las continuas con `LinearEmbeddings` y las categóricas
  con `CategoricalEmbeddings` (un `nn.Embedding` por variable, con sesgo propio),
  más un token [CLS] cuya representación final da la predicción.
- Backbone: bloques de atención multicabeza + red feed-forward con ReGLU por
  defecto, prenormalización (`LayerNorm` antes de cada subbloque; el primer bloque
  no normaliza antes de la atención) y salida `LayerNorm → ReLU → Linear`.
- `get_default_kwargs(n_blocks=3)`: `d_block` 192, 8 cabezas, `attention_dropout`
  0,2, `ffn_d_hidden_multiplier` 4/3, `ffn_dropout` 0,1, `residual_dropout` 0.
- `make_parameter_groups()`: weight decay 0 para los embeddings (CLS, continuas y
  categóricas), las normalizaciones y todos los sesgos.
- `make_default_optimizer()`: AdamW con `lr = 1e-4` y `weight_decay = 1e-5`.

### Configuraciones de búsqueda (dataset covtype, ~580.000 filas)

El repositorio de TabM no tiene carpeta de FT-Transformer.

**Repositorio original del artículo de FT-Transformer** (Gorishniy et al., 2021,
arXiv 2106.11959): `https://github.com/yandex-research/rtdl-revisiting-models`,
archivo `output/covtype/ft_transformer/tuning/0.toml`. Consultado el 2026-11-28.
- Fijos: `activation = 'reglu'`, `d_ffn_factor = 1.333`, `initialization = 'kaiming'`,
  `n_heads = 8`, `prenormalization = true`, `residual_dropout = 0.0`,
  `normalization = 'quantile'`, `batch_size = 1024`, `eval_batch_size = 8192`,
  `patience = 16`, épocas sin límite práctico, optimizador `adamw`, `n_trials = 50`.
- Buscados: `n_layers` entero [1, 6]; `d_token` [64, 512] (`'$d_token'`, notación
  propia no verificada, probablemente múltiplo del número de cabezas);
  `attention_dropout` U[0; 0,5]; `ffn_dropout` U[0; 0,5]; `lr` logU[3e-5; 3e-4];
  `weight_decay` logU[1e-6; 1e-3].

**Repositorio de TabR**: `https://github.com/yandex-research/tabular-dl-tabr`,
archivo `exp/ft_transformer/why/classif-cat-large-0-covertype/0-tuning.toml`.
Consultado el 2026-11-28. Es la versión del benchmark de Grinsztajn et al. (carpeta
`why`), no el covtype completo (tamaño no verificado).
- Fijos: `batch_size = 256`, `patience = 16`, épocas sin límite, `AdamW`,
  `num_policy = "quantile"`, `n_trials = 100`.
- Buscados: `n_blocks` entero [1, 4]; `d_token` entero [16, 384], paso 8;
  `attention_dropout` U[0; 0,5]; `ffn_d_hidden_factor` U[0,667; 2,667];
  `ffn_dropout` U[0; 0,5]; `residual_dropout` {0} ∪ U[0; 0,2]; `lr` logU[1e-5; 1e-3];
  `weight_decay` {0} ∪ logU[1e-6; 1e-4].
- Sin verificar: número de cabezas, activación e inicialización (están en su
  código, no en el archivo), y si el artículo de TabM usó estos resultados.

### Código del repositorio original (`bin/ft_transformer.py`, `bin/tune.py`, `lib/data.py`, `lib/deep.py`)

Consultado el 2026-11-28.
- **`'$d_token'`** (`bin/tune.py`): los límites deben ser múltiplos del número de
  cabezas y se muestrea con `trial.suggest_int('d_token', low, high, n_heads)`: con
  8 cabezas y [64, 512], los valores son 64, 72, ..., 512.
- **`?` en las distribuciones** (`bin/tune.py`): `trial.suggest_categorical(f'optional_{label}', [False, True])`;
  si es False, se usa el valor por defecto (el primero de la lista). Confirma la
  interpretación de `?loguniform` / `?uniform` para este repositorio (no
  verificado para el de TabR).
- **Embeddings:** numéricas con un peso y un sesgo por variable (el [CLS] es una
  fila extra sin sesgo); categóricas con un único `nn.Embedding` y desplazamientos
  por variable. Inicialización `kaiming_uniform_(a = √5)`. Con
  `initialization = 'kaiming'`, las capas lineales de la atención mantienen la
  inicialización por defecto de PyTorch y sus sesgos se ponen a cero.
- **Pérdida:** en binaria, `binary_cross_entropy_with_logits` con una sola salida.
- **Weight decay:** 0 para los parámetros cuyo nombre contiene `tokenizer`,
  `.norm` o `.bias`.
- **Entrenamiento:** sin programación de la tasa de aprendizaje y sin recorte de
  gradiente. Parada temprana con `zero.ProgressTracker(patience)` sobre la
  métrica de validación (semántica exacta de la paciencia no verificada:
  librería externa).
- **Normalización `quantile`** (`lib/data.py`): `QuantileTransformer` con
  `output_distribution = 'normal'`, `n_quantiles = max(min(n_train // 30, 1000), 10)`,
  `subsample = 1e9`; antes de ajustar se suma a train un ruido de desviación
  `1e-3 / max(std, 1e-3)` por columna.

Diferencias del paquete `rtdl_revisiting_models` respecto a ese código de 2021: el
paquete implementa el modelo con sus propios módulos (`LinearEmbeddings`,
`CategoricalEmbeddings` con sesgo, `_CLSEmbedding`) y sus propios grupos de
weight decay (`make_parameter_groups`: sin decay en embeddings, normalizaciones y
sesgos). Es la implementación oficial que se usa.

## Entorno de Kaggle

Diagnóstico ejecutado por el autor en un notebook de Kaggle el 2026-11-28, sin
acelerador seleccionado (por eso PyTorch aparece en su versión para CPU):

- Python 3.13.18.
- `torch` 2.11.0+cpu (sin GPU).

Repetido con el acelerador GPU T4 ×2 (mismo día): Python 3.13.16; `torch`
2.11.0+cu130, CUDA 13.0, GPU disponible; 2 × Tesla T4. Resto de versiones y
rutas, iguales.
- Preinstalados: numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, xgboost 3.4.1,
  lightgbm 4.6.0, optuna 5.1.0, pyyaml 6.0.3. No instalados: tabm,
  rtdl_num_embeddings, rtdl_revisiting_models.
- Ruta del dataset: `/kaggle/input/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv`
  (y las cinco variantes).
- Aceleradores ofrecidos: GPU T4 ×2 y TPU v5e-8.

Nota: la T4 no admite bf16, así que el AMP del código oficial de TabM (que solo
se activa con bf16) no se activaría en ella.

## Precios de GPU en la nube (orientativos)

Búsqueda web del 2026-11-29. Son agregadores y artículos de terceros, con cifras
que a veces se contradicen: confirmar en la web de cada proveedor antes de pagar.

- **RunPod / Vast.ai (RTX 4090):** Vast.ai ~0,22-0,54 $/h (mercado, varias ofertas);
  RunPod ~0,34 $/h (Community/spot) y ~0,69-0,89 $/h (Secure/on-demand). Fuente
  principal: comparativa de AltStreet del 2026-11-18
  (https://altstreet.investments/tools/gpu/gpu-price-comparison).
- **A100 80 GB:** RunPod ~1,19-1,89 $/h; Vast.ai ~0,39-1,20 $/h; Lambda 1,29-2,79 $/h
  (fuentes contradictorias). https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/,
  https://gpuinsights.net/gpu-cloud-pricing-comparison-2026/
- **Google Colab (unidades de cómputo):** ~0,10 $ por unidad; T4 ~1,2 unidades/h
  (~0,12 $/h), L4 ~1,7 (~0,17 $/h), A100 40 GB ~5,4 (~0,54 $/h). Asignación de GPU no
  garantizada. https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
  (tabla revisada el 2026-03-10). Sin página oficial de precios en la búsqueda.
- **AWS EC2 on-demand (Europa):** g4dn.xlarge (T4) ~0,59-0,62 $/h; g6.xlarge (L4)
  ~1,02 $/h; g5.xlarge (A10G) ~1,12 $/h. Agregadores DoiT y Holori
  (https://www.doit.com/compute/spot/eu-west-1/g4dn.xlarge,
  https://www.doit.com/compute/spot/eu-west-2/g6.xlarge,
  https://www.doit.com/compute/spot/eu-west-1/g5.xlarge).

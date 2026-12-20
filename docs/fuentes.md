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

### Límites de las ejecuciones en segundo plano (NO verificado en la documentación oficial)

Búsqueda web del 2026-11-29. Son fuentes de terceros que citan la documentación de
Kaggle (consultada en oct. 2025), no la página oficial:
- Una versión guardada (*Save & Run All*) debe terminar en 12 h con CPU o GPU
  (9 h con TPU); si se pasa, la versión no se guarda.
  https://phonchi.github.io/PDS_book/kaggle-explore.html,
  https://dev.to/dev_yadav_26252073f3a3761/kaggle-gave-you-12-hours-your-training-job-needed-more-32fc
- La ejecución empieza en un entorno nuevo; lo que quede en `/kaggle/working`
  (hasta 20 GB) se guarda con la versión.
  https://huggingface.co/datasets/John6666/forum2/blob/8c36d28f36c99a14ea01ea6a2db7d6d671968338/kaggle_dead_kernel_error.md
- Cuota de 30 h de GPU por semana (coincide con lo que muestra la cuenta del autor).

Observado por el autor (2026-11-29):
- Una sesión interactiva se cerró sola por inactividad tras algo más de una hora
  con un intento de FT-Transformer en marcha.
- Dos ejecuciones en segundo plano se quedaron en cola sin arrancar (35 min y 2 h)
  y se cancelaron.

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
- **AWS: cuota de GPU en cuentas nuevas** (consultado el 2026-11-29).
  - Verificado en la documentación oficial
    (https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html):
    las cuotas "Running On-Demand G and VT instances" y "All G and VT Spot Instance
    Requests" tienen valor por defecto **0** y son ajustables. La página dice que
    EC2 sube las cuotas automáticamente según el uso, o que se puede pedir un
    aumento. No da plazos.
  - Verificado en la documentación oficial
    (https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html):
    el plan gratuito dura 6 meses o hasta agotar los créditos, y no incluye
    servicios "que podrían agotar los créditos". El paso al plan de pago se hace
    desde la consola (*Upgrade plan*), y los créditos que queden se aplican a las
    facturas siguientes.
  - NO verificado: no se ha podido confirmar si el plan gratuito bloquea las
    instancias con GPU. Los créditos de bienvenida, de 100 $ y hasta 200 $, solo
    constan en resultados de búsqueda.
  - NO verificado: según respuestas de la comunidad en repost.aws, la petición se
    hace en vCPU (g4dn.xlarge = 4 vCPU) y por región. También dicen que puede tardar
    y que las cuentas nuevas pueden recibir más escrutinio o una denegación. La guía
    oficial (https://repost.aws/knowledge-center/ec2-on-demand-instance-vcpu-increase)
    no se pudo leer (HTTP 403).

## RunPod (plataforma elegida para las redes)

### Precios de los Pods con GPU

Leído en https://www.runpod.io/pricing (página "Updated November 26, 2026") y
https://docs.runpod.io/pods/pricing el 2026-11-29. Precios en $ por GPU y hora:
*Secure Cloud* / *Community Cloud*. La RAM y las vCPU son por GPU.

| GPU | VRAM | RAM | vCPU | Secure | Community |
|---|---|---|---|---|---|
| RTX A5000 | 24 GB | 25 GB | 9 | 0,27 | 0,16 |
| RTX 3090 | 24 GB | 125 GB | 16 | 0,50 | 0,22 |
| RTX 4090 | 24 GB | 41 GB | 6 | 0,89 | 0,34 |
| RTX 5090 | 32 GB | 35 GB | 9 | 1,39 | 0,69 |
| L4 | 24 GB | 50 GB | 12 | 0,69 | 0,44 |
| A40 | 48 GB | 50 GB | 9 | 0,59 | 0,35 |
| L40S | 48 GB | 94 GB | 16 | 1,09 | 0,79 |
| A100 PCIe 80 GB | 80 GB | 117 GB | 8 | 2,09 | 1,19 |
| A100 SXM 80 GB | 80 GB | 125 GB | 16 | 2,19 | 1,39 |
| H100 PCIe | 80 GB | 188 GB | 16 | 2,89 | 1,99 |

- No ofrecen la Tesla T4.
- No muestran precios *spot* (interrumpibles).
- Facturación por segundo (cómputo y discos), sin coste por transferencia de datos.
- Almacenamiento:
  - disco del contenedor: 0,10 $/GB/mes; se borra al parar el Pod;
  - disco de volumen: 0,10 $/GB/mes en marcha y 0,20 $/GB/mes parado; se conserva
    hasta borrar el Pod;
  - volumen de red: 0,07 $/GB/mes.
- Saldo y límites:
  - hace falta saldo para al menos una hora de la configuración elegida;
  - el Pod se para al llegar el saldo a 0;
  - el límite de gasto por defecto es de 80 $/h.

### Funcionamiento de los Pods

Leído en la documentación oficial el 2026-11-29 (sin fecha en las páginas):
https://docs.runpod.io/pods/overview.md, https://docs.runpod.io/pods/manage-pods.md,
https://docs.runpod.io/pods/storage/types.md, https://docs.runpod.io/storage/network-volumes.md,
https://docs.runpod.io/pods/maintenance-and-outages.md,
https://docs.runpod.io/pods/connect-to-a-pod.md, https://docs.runpod.io/pods/configuration/use-ssh.md.

- **Secure Cloud:** "Operates in T3/T4 data centers, providing high reliability and
  security". **Community Cloud:** "Connects individual compute providers to users
  through a vetted, secure peer-to-peer system". No dan cifras de disponibilidad.
- **Volúmenes de red** (persisten aunque se borre el Pod y se pueden conectar a otro):
  "only available for Pods in the Secure Cloud". Se conectan al crear el Pod.
- **Parar un Pod** libera la GPU y conserva `/workspace` (disco de volumen); el disco
  del contenedor se borra. Al arrancarlo de nuevo puede no haber GPU libre en esa
  máquina ("You may be allocated zero GPUs if capacity has changed").
- **Terminar un Pod** borra todo lo que no esté en un volumen de red.
- Mantenimiento planificado: aviso previo por correo; cortes no planificados: puede
  que solo se avise después. La documentación no dice si el anfitrión de Community
  Cloud puede recuperar la máquina durante una ejecución.
- **Conexión:**
  - terminal web, sin configurar nada; "Not recommended for long-running processes";
  - JupyterLab, en plantillas como "Runpod PyTorch";
  - SSH con clave pública registrada en la cuenta. Hay dos modos: el básico no
    admite SCP/SFTP; el de IP pública con el puerto 22 expuesto sí, y las
    plantillas oficiales de PyTorch ya lo traen preparado.
- La documentación no lista las versiones de PyTorch, CUDA y Python de las plantillas.

### Entorno del Pod (diagnóstico del 2026-11-29)

- Plantilla oficial "PyTorch 2.8.0", imagen `runpod/pytorch:2.2.0-cu1320-torch280-ubuntu2404`.
- Python 3.12.3; `torch` 2.8.0+cu129 (CUDA 12.9); GPU NVIDIA GeForce RTX 5090.
- CPU AMD EPYC 9554 (64 núcleos). `nproc` muestra 256: son los hilos de la máquina
  entera, no los asignados al Pod. El límite real (`/sys/fs/cgroup/cpu.max` =
  `3113000 100000`) es de unas **31 CPU**. Por eso el `cpu_count` que guarda cada
  intento (256) no refleja lo que usa el Pod.
- RAM de la máquina: 503 GB (`free`; tampoco es necesariamente la del Pod).
- Centro de datos EU-CZ-1, Secure Cloud. `/workspace` es el volumen de red
  (sistema de archivos MooseFS, `mfs#eu-cz-1.runpod.net`).

### Incidencia del volumen de red (2026-11-30)

Observado por el autor (no es una fuente externa):
- Hacia las 13:59 UTC murió la búsqueda de TabM (semilla 1, intento 85). Desde
  entonces, leer `results/logs/search_tabm_seed1.log` y `results/optuna/tabm.db` se
  cuelga, y ni `timeout` corta la lectura (espera de E/S no interrumpible).
- `ls` y la escritura de archivos nuevos siguen funcionando.
- El bucle pasó al MLP de la semilla 2 a las 15:07 UTC, y `ls` no mostraba ningún log
  de FT-Transformer de la semilla 1. Pero `ft_transformer.db`, descargado después,
  contiene ese estudio (intentos 14:30-14:42 UTC): FT-Transformer sí llegó a correr.
  El volumen perdió escrituras de esa franja. El log desapareció, el tamaño y la
  fecha de `ft_transformer.db` se quedaron en los de las 09:30, y el archivo quedó
  truncado (79 páginas según su cabecera, 78 en disco).
- JupyterLab se quedó en "initializing", y la descarga de archivos daba "network
  issue". Reiniciar el Pod no lo arregló. Más tarde, `mlp.db` y `ft_transformer.db`
  sí se pudieron descargar; `tabm.db`, no.

Página de estado de RunPod (https://uptime.runpod.io/), búsqueda web del 2026-11-30:
no aparece ninguna incidencia de noviembre de 2026 en EU-CZ-1.

Soporte de RunPod (https://www.runpod.io/contact-us, búsqueda del 2026-11-30): correo
help@runpod.io, con respuesta en 3-5 días laborables, o un ticket en
https://contact.runpod.io/hc/en-us/requests/new. El formulario de la consola
respondió con un asistente de IA, sin botón para enviar el caso a una persona.

SQLite sobre sistemas de archivos en red (https://sqlite.org/useovernet.html,
búsqueda del 2026-11-30; solo vistos fragmentos de la página): los mantenedores no
lo recomiendan ni lo soportan. La sincronización a disco es menos fiable que en local,
y algunos sistemas implementan mal los bloqueos, lo que ha corrompido bases de
datos. Aquí cada archivo lo escribe un solo proceso, así que los bloqueos no
deberían ser la causa. Lo que hace a SQLite más vulnerable es que el sistema de
archivos no garantice las escrituras.

API S3 de los volúmenes de red (https://docs.runpod.io/storage/s3-api, consultada el
2026-11-30): permite listar, subir y descargar archivos del volumen sin ningún Pod
encendido, con la AWS CLI (`aws s3 cp --region <centro> --endpoint-url
https://s3api-<centro>.runpod.io/ s3://<ID del volumen>/<ruta> <destino>`). Las claves
se crean en la consola (*Settings → S3 API Keys*). Solo funciona con volúmenes de red
y en algunos centros de datos. La raíz del bucket es la raíz del volumen, que en el
Pod es `/workspace`. Con errores 502, la documentación recomienda subir
`AWS_MAX_ATTEMPTS` a 10 o más. La última de ese
centro de datos es un problema de red del 19 de agosto de 2026
(https://uptime.runpod.io/incident/1021847), resuelto en una hora. NO verificado que
el resultado de la búsqueda refleje el estado de hoy.

### RTX PRO 4500 (Blackwell)

Búsqueda web del 2026-11-29, cuando en EU-CZ-1 (centro de datos del volumen de red)
no había RTX 4090 libres; solo RTX PRO 4500 y RTX 3090.
- Especificaciones de NVIDIA (edición servidor,
  https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/):
  51 TFLOPS en FP32, 32 GB GDDR7, 800 GB/s y 165 W. La edición estación de trabajo
  tiene 896 GB/s y 200 W.
- Precio en RunPod: NO verificado. Su página del modelo
  (https://www.runpod.io/gpu-models/rtx-pro-4500) dice "desde 0,72 $/h", pero otras
  páginas de RunPod dan 1,58-1,79 $/h. Hay que confirmarlo en la consola.

NO verificado: las cifras de FP32 que se usaron para elegir la GPU (RTX 4090 ~82
TFLOPS, RTX 3090 ~36, RTX A5000 ~28, A100 19,5 en FP32 y más en TF32) son de memoria,
no de la ficha de NVIDIA. La velocidad real se mide en la piloto.

## CodeCarbon (medición de energía)

Búsquedas web del 2026-12-02 (fragmentos; falta leer el código del paquete):
- Versión: un agregador de PyPI (https://pepy.tech/projects/Codecarbon) da la 3.3.3,
  publicada el 2026-11-22. NO verificado en PyPI: hay que confirmarla al instalar.
- Método (https://docs.codecarbon.io/latest/explanation/methodology/): muestrea la
  potencia de CPU, GPU y RAM a intervalos fijos (`measure_power_secs`, 15 s por
  defecto) y la integra. Multiplica por el PUE; las columnas por componente del CSV
  ya lo incluyen.
- GPU NVIDIA: se lee con NVML (`nvidia-ml-py`), a nivel de dispositivo. Todo el
  consumo de la GPU se atribuye a la ejecución; `tracking_mode` solo afecta a CPU y
  RAM. NO verificado qué contador de NVML usa.
- CPU: en Linux, RAPL (archivos de `/sys/class/powercap`) si existen y se pueden
  leer; mide solo los chips de CPU (https://docs.codecarbon.io/latest/explanation/rapl/).
  En Windows con Intel usaba Intel Power Gadget, que está descontinuado. Sin
  medición directa, estima con el TDP del modelo de CPU (tabla de más de 2.000 CPU;
  85 W si no la encuentra) y, si hay `psutil`, con la carga de la CPU.
- CORREGIDO con el código instalado (codecarbon 3.3.3, comprobado el 2026-12-02):
  - En Windows 11, la CPU se mide con el Energy Meter Interface de Windows
    (`codecarbon/core/windows_emi.py`), que da acceso a los contadores RAPL de la
    CPU, Intel o AMD, sin drivers ni permisos de administrador. Prueba en el
    portátil (i7-10510U): modo `windows_emi`, unos 13 W de CPU bajo carga.
  - La RAM se estima (`codecarbon/external/ram.py`): 5 W por módulo en x86; en el
    portátil salen 10 W.
  - La GPU NVIDIA se mide con el contador de energía acumulada de NVML
    (`nvmlDeviceGetTotalEnergyConsumption`, en `core/gpu_nvidia.py`).
  - En el Pod, la CPU dependerá de que el contenedor deje leer RAPL; si no, se
    estima. Pendiente de comprobar en la ejecución.
- COMPROBADO en la evaluación final (2026-12-03): en el Pod, las 45 ejecuciones
  registran `codecarbon_cpu_mode = "cpu_load"`, es decir, el contenedor no deja leer
  RAPL y la CPU se ESTIMA. Según el código instalado (`external/hardware.py`,
  `_get_power_from_cpu_load`, con `tracking_mode = "machine"`, el valor por defecto
  de `emissions_tracker.py`): potencia = TDP del modelo de CPU × (0,1 + 0,9 ×
  carga³), con la carga de toda la máquina que ve `psutil`. En un servidor
  compartido (AMD EPYC 9554, con unas 31 CPU asignadas al Pod) esa carga puede
  incluir procesos de otros usuarios, así que la cifra de CPU del Pod es solo
  orientativa. La GPU sí se mide (NVML, dispositivo dedicado). En el portátil, las
  60 ejecuciones registran `windows_emi` (CPU medida).

## Métrica de la parada temprana en cada librería (comprobado el 2026-12-11)

Comprobación empírica en el portátil con xgboost 3.4.1, lightgbm 4.7.0 y
scikit-learn 1.9.1: datos sintéticos (20.000 filas de validación, 4,4 % de
positivos), 20 árboles, y comparación del valor que registra cada librería en su
última ronda con `average_precision_score` sobre las mismas predicciones.
- LightGBM, `metric="average_precision"`: 0,225688 frente a 0,225688 (idénticos
  hasta el decimal 15). Es la misma definición que scikit-learn.
- XGBoost, `eval_metric="aucpr"`: 0,24694 frente a 0,24763. Difiere ligeramente; la
  causa probable es que XGBoost calcula el área con otra fórmula (no verificado en
  su código fuente).
Las redes usan `average_precision_score` directamente (`src/models/nn_training.py`).

## Licencia y condiciones de uso de BAF (consultado el 2026-12-11)

- Artículo (versión HTML, <https://ar5iv.labs.arxiv.org/html/2211.13358>): no indica
  ninguna licencia para el dataset; en la lista de comprobación de NeurIPS, a la
  pregunta "Did you mention the license of the assets?" responden "[N/A]".
  Sección 5 ("Limitations and Intended Uses"), literal: "this dataset should only
  be used for the purpose of evaluating ML methods and Fair ML interventions" y
  "Models trained on this data should not be directly employed in real-world fraud
  detection scenarios".
- Repositorio <https://github.com/feedzai/bank-account-fraud>: el README no indica
  licencia del dataset; el archivo LICENSE es Apache 2.0 y cubre el código, con la
  nota "For commercial uses of the code please contact oss-licenses@feedzai.com".
- Página de Kaggle del dataset: campo "License" = CC BY-NC-SA 4.0 (comprobado por el
  autor en el navegador el 2026-12-11; no se pudo leer de forma automática). El
  datasheet (PDF) no se pudo leer.

## Resultados de referencia del artículo de BAF en Base (consultado el 2026-12-13)

Fuente: <https://ar5iv.labs.arxiv.org/html/2211.13358> (versión HTML del artículo).
- En Base solo se evalúa LightGBM: 100 configuraciones muestreadas, rendimiento como
  TPR al 5 % de FPR (sección 4, Figura 1). Los valores de TPR solo aparecen en la
  figura; el texto no da cifras exactas.
- Equidad (sección 4), literal: "the base dataset alone provides a demanding fairness
  challenge, with the top performing models lying around 0.3 FPR ratio".
- Partición (sección 3.2): "the first six months for training, the last two for
  testing" (meses 0–5 de entrenamiento, 6–7 de test; distinta de la de este trabajo).
- El artículo no dice si el umbral del 5 % se fija en validación o en test.
- No evalúa XGBoost ni redes neuronales como clasificadores.

## Conclusión de Sun et al. [11] sobre función objetivo frente a arquitectura (consultado el 2026-12-20)

Fuente: <https://www.mdpi.com/2079-3197/13/12/290> (Computation 2025, 13(12), 290).
- Resumen, literal: "Under extreme imbalance, objective choice and operating point
  matter at least as much as architecture."
- Introducción, literal: "we provide a controlled evaluation demonstrating that the
  choice of objective function outweighs the choice of model family."
- Las frases de la discusión y las conclusiones (secciones 4.1 y 4.4) no se pudieron
  leer literalmente (página truncada); no verificadas.
- Consecuencia: la memoria cita la formulación del resumen ("al menos tanto como"),
  que es la más prudente de las dos.

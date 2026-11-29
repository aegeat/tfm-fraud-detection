# Lanzador de Kaggle

Celdas del notebook de Kaggle que ejecuta el proyecto en GPU. El notebook solo
lanza: todo el código está en `src/` y se clona desde GitHub. Nada del proyecto
depende de Kaggle; lo único específico es `configs/kaggle.yaml`.

## Configuración del notebook (panel derecho)

- **Input:** dataset "Bank Account Fraud Dataset Suite (NeurIPS 2022)".
- **Accelerator:** GPU T4 ×2.
- **Internet:** activado (para clonar e instalar).
- **Environment:** "Pin to original environment", para que la imagen de Kaggle
  (y su PyTorch) no cambie entre ejecuciones.

## Celdas

### 1. Clonar el repositorio

Se clona fuera de `/kaggle/working` para que el código no se mezcle con los
resultados descargables.

Repositorio público:

```python
!git clone --depth 1 https://github.com/aegeat/tfm-fraud-detection.git /tmp/tfm
%cd /tmp/tfm
!git log --oneline -1
```

Repositorio privado: guardar un token de GitHub (solo lectura) como secreto de
Kaggle (*Add-ons → Secrets*, nombre `GITHUB_TOKEN`) y usar:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone --depth 1 https://{token}@github.com/aegeat/tfm-fraud-detection.git /tmp/tfm
%cd /tmp/tfm
!git log --oneline -1
```

### 2. Instalar dependencias y el proyecto

PyTorch no se reinstala: se usa el de Kaggle (ver `docs/decisiones.md`).

```python
!pip install -q -r requirements.txt
!pip install -q --no-deps -e .
```

### 3. Comprobar el entorno

```python
!python -c "import torch, pandas, sklearn; print('torch', torch.__version__, '| GPU', torch.cuda.is_available(), '| pandas', pandas.__version__, '| sklearn', sklearn.__version__)"
!pip install -q pytest==9.2.0
!python -m pytest -q
```

Al instalar, pip muestra avisos de conflictos con librerías preinstaladas de
Kaggle (ydata-profiling, google-colab, cudf, numba...) que prefieren versiones
antiguas de pandas o numpy. El proyecto no las usa: se pueden ignorar. Solo
importan errores del tipo "Could not find a version" o "Failed building wheel".

### 3b. Medir una época de cada red (opcional, unos minutos)

Entrena cada red con sus hiperparámetros por defecto durante una sola época y
muestra el tiempo. Sirve para estimar el coste de una búsqueda antes de lanzarla.

```python
!python -m src.train --config configs/kaggle.yaml --model mlp --max-epochs 1
!python -m src.train --config configs/kaggle.yaml --model tabm --max-epochs 1
!python -m src.train --config configs/kaggle.yaml --model ft_transformer --max-epochs 1
```

Si el código ha cambiado en GitHub después de clonar, actualizarlo antes con
`!git pull` (desde `/tmp/tfm`).

### 4. Lanzar la búsqueda

Ejemplo (prueba piloto de las redes). Cada comando se ejecuta en un proceso nuevo,
así que usa las librerías recién instaladas.

```python
!python -m src.search --config configs/kaggle.yaml --model mlp --n-trials 3
!python -m src.search --config configs/kaggle.yaml --model tabm --n-trials 3
!python -m src.search --config configs/kaggle.yaml --model ft_transformer --n-trials 3
```

### 5. Recuperar los resultados

Los estudios quedan en `/kaggle/working/results/optuna/<modelo>.db`. Se descargan
desde el panel *Output* del notebook (o de la versión guardada) y se copian a
`results/optuna/` del repositorio local.

Para continuar una búsqueda en otra sesión, subir antes el `.db` como dataset de
Kaggle y copiarlo a `/kaggle/working/results/optuna/` antes del paso 4: la
búsqueda se reanuda donde se quedó.

## Ejecuciones largas

Una sesión interactiva se corta por inactividad (con FT-Transformer se cerró tras
algo más de una hora). Para ejecuciones de horas, usar
*Save Version → Save & Run All (Commit)*: se ejecuta en segundo plano con el
navegador cerrado y el contenido de `/kaggle/working` queda guardado en la versión.

- Se ejecutan TODAS las celdas del notebook, en un entorno nuevo: dejar solo las
  necesarias (clonar, instalar, búsqueda, listar resultados).
- Límite de 12 h por versión con GPU; si se pasa, la versión no se guarda y se
  pierde todo (ver `docs/fuentes.md`, no verificado en la documentación oficial).
  Por eso la búsqueda se limita con `timeout`, que la corta a las 11 h: los
  intentos ya completados están en el `.db` y la versión se guarda. Un intento
  cortado a medias queda sin completar y se repite al reanudar.

```python
!timeout 11h python -m src.search --config configs/kaggle.yaml --model ft_transformer --n-trials 3
```

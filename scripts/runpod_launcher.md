# Lanzador de RunPod

Cómo ejecutar el proyecto en una GPU de RunPod. Todo el código está en `src/` y se
clona desde GitHub; lo único específico de RunPod es `configs/runpod.yaml`.
Decisiones en `docs/decisiones.md`; entorno y precios en `docs/fuentes.md`.

## Una sola vez

1. **Volumen de red** (*Storage → New Network Volume*), 10 GB, en un centro de
   datos con la GPU elegida. Se monta en `/workspace` y sobrevive al Pod.
2. **Pod:** *Pods → Deploy*, Secure Cloud, con el volumen de red seleccionado,
   1 × RTX 5090 y la plantilla oficial "PyTorch 2.8.0"
   (`runpod/pytorch:2.2.0-cu1320-torch280-ubuntu2404`, Python 3.12).
3. **Clonar, instalar y comprobar** (terminal web del Pod: *Connect → Web Terminal*):

   ```bash
   cd /workspace
   git clone https://github.com/aegeat/tfm-fraud-detection.git tfm
   cd tfm
   pip install -q -r requirements.txt
   pip install -q --no-deps -e .
   pip install -q pytest==9.2.0
   python -m pytest -q
   ```

   PyTorch no se instala: se usa el de la plantilla.
4. **Dataset:** subir `Base.csv` a `/workspace/data/`. Se abre JupyterLab
   (*Connect → HTTP Services → Jupyter Lab*), se crea la carpeta `data` y se
   arrastra el archivo. Debe quedar FUERA de `tfm/`, para que no acabe en el
   repositorio (licencia). Comprobación: 213.427.735 bytes y
   `md5sum` = `47b16cd0c697d1c6439efc145ae70124`.

## En cada sesión

Si el Pod es nuevo, el volumen ya tiene el código, el dataset y los resultados.
Basta con reinstalar las dependencias, porque el Python del Pod no está en el
volumen:

```bash
cd /workspace/tfm
git pull
pip install -q -r requirements.txt
pip install -q --no-deps -e .
```

Si `pip install -r requirements.txt` falla con `Cannot uninstall cryptography ...
no RECORD file was found` (la instaló Debian, no pip; la pide CodeCarbon), se
instala antes la nueva encima, sin tocar la del sistema, y se repite:
`pip install -q --ignore-installed cryptography`.

## Ejecuciones largas (en segundo plano)

La terminal web no está pensada para procesos largos. Con `nohup ... &` el proceso
sigue aunque se cierre el navegador; la salida va a un archivo de log. `python -u`
escribe el log sin retraso.

```bash
mkdir -p /workspace/results/logs
cd /workspace/tfm
nohup sh -c 'for m in mlp tabm ft_transformer; do python -u -m src.search --config configs/runpod.yaml --model $m --n-trials 3; done' > /workspace/results/logs/pilot.log 2>&1 &
```

- Ver el progreso: `tail -f /workspace/results/logs/pilot.log`. `Ctrl+C` deja de
  mirar el log, pero no detiene la ejecución.
- ¿Sigue en marcha?: `ps aux | grep src.search` y `nvidia-smi`.
- Los estudios quedan en `/workspace/results/optuna/<modelo>_seed<semilla>.db`, un
  archivo por modelo y semilla. Si la ejecución se corta, al relanzar el mismo
  comando la búsqueda continúa donde se quedó.

### Búsqueda completa de las redes (N = 100, semillas 0, 1 y 2)

Las pilotos se apartan antes a `pilot/`, para no mezclarlas con la búsqueda
definitiva. Una sola GPU: todo en serie, semilla a semilla. Cada combinación de red
y semilla escribe su propio log; con `>>` se añade al final, así que relanzar no
borra el log anterior.

```bash
mkdir -p /workspace/results/optuna/pilot /workspace/results/logs
mv /workspace/results/optuna/*.db /workspace/results/optuna/pilot/
cd /workspace/tfm
nohup sh -c 'for s in 0 1 2; do for m in mlp tabm ft_transformer; do python -u -m src.search --config configs/runpod.yaml --model $m --n-trials 100 --seed $s >> /workspace/results/logs/search_${m}_seed${s}.log 2>&1; done; done' > /workspace/results/logs/loop.log 2>&1 &
```

La salida del propio bucle va a `loop.log`: si `sh` no puede ejecutar una búsqueda
(por ejemplo, porque no puede crear su log), el aviso queda ahí.

Hasta el 2026-11-30 cada modelo guardaba todas sus semillas en un solo archivo
(`<modelo>.db`). Para pasar uno de esos archivos al formato actual:
`python -m src.split_studies /workspace/results/optuna/<modelo>.db`.

Progreso (intentos terminados en cada log):

```bash
grep -c "finished with value" /workspace/results/logs/search_*.log
```

Si el Pod se reinicia o el proceso muere, se relanza el mismo `nohup` (sin el `mv`):
cada búsqueda continúa donde se quedó, y las ya completas solo imprimen su resumen.

### Evaluación final de las redes (3 configuraciones × 5 semillas)

Requiere tener en `/workspace/results/optuna/` los 9 `.db` de las redes
(`<red>_seed<0|1|2>.db`). Es reanudable: lo ya hecho no se repite.

```bash
cd /workspace/tfm && nohup sh -c 'for m in mlp tabm ft_transformer; do python -u -m src.evaluate --config configs/runpod.yaml --model $m >> /workspace/results/logs/final_${m}.log 2>&1; done' > /workspace/results/logs/final_loop.log 2>&1 &
```

Resultados en `/workspace/results/final/`: `runs/` (un JSON por entrenamiento),
`predictions/` y `models/`. Se descarga la carpeta `final` entera a `results/final/`.

## Modelos de CPU (en el PC local, Windows)

Regresión logística, Random Forest, XGBoost y LightGBM se buscan en local (ver
`docs/decisiones.md`). En `cmd`, desde la raíz del repositorio:

```bat
.venv\Scripts\activate
mkdir results\logs
for %s in (0 1 2) do @for %m in (logreg rf xgboost lightgbm) do python -u -m src.search --config configs/local.yaml --model %m --n-trials 100 --seed %s > results\logs\search_%m_seed%s.log 2>&1
```

Si se corta (apagado, cierre de la ventana), se relanza la misma línea: cada
búsqueda continúa donde se quedó. Si los estudios de esa máquina siguen en el
formato antiguo (`<modelo>.db`, todas las semillas juntas), antes hay que separarlos
con `python -m src.split_studies results/optuna/<modelo>.db`.

Evaluación final de los modelos de CPU, también en `cmd`:

```bat
for %m in (logreg rf xgboost lightgbm) do python -u -m src.evaluate --config configs/local.yaml --model %m >> results\logs\final_%m.log 2>&1
```

## Al terminar

Parar o terminar el Pod (se cobra por segundo mientras esté encendido). Lo que
está en `/workspace` se conserva. Para llevar los `.db` al repositorio local, se
descargan desde JupyterLab (clic derecho → *Download*) a `results/optuna/`.

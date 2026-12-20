"""Bucle de entrenamiento común a las redes (MLP y TabM).

Replica la configuración del código oficial de TabM (ver docs/fuentes.md):
AdamW, lotes de 1024, recorte del gradiente a norma 1, entropía cruzada con dos
salidas y parada temprana con paciencia de 16 épocas. La parada temprana vigila
el AUC-PR de validación, como en los GBDT.

Conceptos de PyTorch que aparecen aquí (resumen; el detalle, en cada función):
- Tensor: el array de PyTorch. Como un array de numpy, pero puede vivir en la
  GPU y recuerda las operaciones hechas con él para calcular gradientes.
- Dispositivo (device): dónde están los tensores y el modelo, "cpu" o "cuda"
  (GPU). Modelo y datos tienen que estar en el mismo dispositivo.
- Lotes (batches): en cada época, train se baraja y se reparte en lotes de 1024
  filas; los pesos se actualizan una vez por lote.
- Bucle de entrenamiento: por cada lote, predicción -> pérdida -> gradientes
  (backward) -> actualización de pesos (optimizer.step).

Sobre DataLoader: es la herramienta general de PyTorch para servir lotes (lee
del disco, usa varios procesos, junta filas sueltas en un lote). Aquí no hace
falta: los datos de BAF caben enteros en memoria (y en la GPU), así que cada lote
se obtiene indexando los tensores con un vector de posiciones, como hace el
código oficial de TabM. Es más rápido y permite los lotes de TabM (ver
`iterate_batches`).
"""
import copy

import numpy as np
import rtdl_num_embeddings
import torch
import torch.nn.functional as F
from torch import nn

from src.metrics import auc_pr

BATCH_SIZE = 1024
PATIENCE = 16  # épocas sin mejorar el AUC-PR de validación antes de parar
GRAD_CLIP_NORM = 1.0
MAX_EPOCHS = None  # sin límite, como el código oficial (los tests lo reducen)
EVAL_BATCH_SIZE = 32768  # al predecir no hay gradientes: caben lotes mucho mayores
# (valor del código oficial de TabM; un modelo puede fijar el suyo con el atributo
# `eval_batch_size`, como FT-Transformer)

# Módulos sin weight decay en el código oficial de TabM (`default_zero_weight_decay_condition`
# en paper/lib/deep.py), además de todos los sesgos. Se omiten los de
# rtdl_revisiting_models, que aquí no se usan.
NO_DECAY_MODULES = (
    nn.BatchNorm1d,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    rtdl_num_embeddings.LinearEmbeddings,
    rtdl_num_embeddings.LinearReLUEmbeddings,
    rtdl_num_embeddings._Periodic,
)


def get_device():
    """GPU si hay una disponible (RunPod), CPU si no (local).

    El mismo código funciona en los dos sitios: nada depende de la plataforma.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(split, device):
    """Pasa un NNSplit (arrays de numpy) a tensores en el dispositivo.

    Se mueven una sola vez, al principio, y no lote a lote.
    """
    x_num = torch.as_tensor(split.X_num, device=device)
    x_cat = torch.as_tensor(split.X_cat, device=device)
    return x_num, x_cat


def iterate_batches(n_rows, k, generator):
    """Vectores de posiciones de cada lote de una época, barajados.

    - Una red normal (k = None): una permutación aleatoria de las filas, cortada
      en trozos de BATCH_SIZE. Cada lote es un vector de forma (b,).
    - TabM (k submodelos): k permutaciones independientes, una por submodelo, para
      que cada uno vea los datos en un orden distinto (`share_training_batches =
      false` en el código oficial). Cada lote tiene forma (b, k): la columna j son
      las filas que ve el submodelo j.
    """
    if k is None:
        return torch.randperm(n_rows, generator=generator).split(BATCH_SIZE)
    permutations = torch.rand((k, n_rows), generator=generator).argsort(dim=1)
    return [chunk.T for chunk in permutations.split(BATCH_SIZE, dim=1)]


def scores_from_logits(logits):
    """Probabilidad de fraude a partir de la salida de la red.

    La red da dos números por fila (legítimo, fraude); el softmax los convierte
    en probabilidades. TabM da k pares por fila, uno por submodelo: se promedian
    las probabilidades (no los logits), como en el código oficial.
    """
    probs = torch.softmax(logits, dim=-1)[..., 1]
    return probs.mean(dim=1) if probs.ndim == 2 else probs


@torch.no_grad()  # al predecir no hacen falta gradientes: ahorra memoria y tiempo
def predict_scores(model, split):
    """Probabilidad de fraude de cada fila de un NNSplit, como array de numpy."""
    device = next(model.parameters()).device
    x_num, x_cat = to_tensors(split, device)
    model.eval()  # modo evaluación: desactiva el dropout
    batch_size = getattr(model, "eval_batch_size", EVAL_BATCH_SIZE)
    scores = []
    for start in range(0, len(x_num), batch_size):
        logits = model(x_num[start : start + batch_size], x_cat[start : start + batch_size])
        scores.append(scores_from_logits(logits).cpu())
    return torch.cat(scores).numpy()


def make_optimizer(model, lr, weight_decay):
    """AdamW con los grupos de weight decay del código oficial de cada modelo.

    El weight decay empuja los pesos hacia 0 (regularización).
    - Si el modelo trae sus propios grupos (`make_parameter_groups`, como el
      FT-Transformer del paquete oficial), se usan esos.
    - Si no (MLP y TabM), los del código oficial de TabM: sin weight decay en los
      sesgos ni en los módulos de NO_DECAY_MODULES (ni en sus submódulos).
    """
    if hasattr(model, "make_parameter_groups"):
        return torch.optim.AdamW(model.make_parameter_groups(), lr=lr, weight_decay=weight_decay)
    no_decay = {
        id(param)
        for module in model.modules()
        for name, param in module.named_parameters()
        if name.endswith("bias") or isinstance(module, NO_DECAY_MODULES)
    }
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if id(p) not in no_decay], "weight_decay": weight_decay},
        {"params": [p for p in params if id(p) in no_decay], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def train_nn(model, data, params, seed, grad_clip_norm=GRAD_CLIP_NORM, max_epochs=None):
    """Entrena `model` con train y para cuando el AUC-PR de validación no mejora.

    Si el modelo tiene el atributo `k` (TabM), cada submodelo recibe sus propios
    lotes y la pérdida es la media de las pérdidas de los k submodelos (no la
    pérdida de la predicción media), como exige TabM.
    `grad_clip_norm`: recorte de la norma del gradiente (None = sin recorte; el
    código original de FT-Transformer no lo usa).
    Devuelve el modelo con los pesos de la mejor época. `max_epochs` solo se usa
    en los tests; en la búsqueda no hay límite, como en el código oficial.
    """
    device = get_device()
    model.to(device)  # mueve todos los pesos del modelo al dispositivo
    k = getattr(model, "k", None)

    x_num, x_cat = to_tensors(data["X_train"], device)
    y = torch.tensor(data["y_train"], dtype=torch.long, device=device)  # copia
    generator = torch.Generator().manual_seed(seed)  # barajado reproducible

    optimizer = make_optimizer(model, params["lr"], params["weight_decay"])
    # Peso de la clase positiva: cada fraude cuenta como `pos_weight` legítimos
    class_weight = torch.tensor([1.0, params["pos_weight"]], device=device)

    best_score, best_state, epochs_without_improvement = -np.inf, None, 0
    if max_epochs is None:
        max_epochs = MAX_EPOCHS
    epoch = 0
    while max_epochs is None or epoch < max_epochs:
        model.train()  # modo entrenamiento: activa el dropout
        for idx in iterate_batches(len(y), k, generator):
            idx = idx.to(device)
            optimizer.zero_grad()  # borra los gradientes del lote anterior
            logits = model(x_num[idx], x_cat[idx])  # predicción (forward)
            # TabM: (b, k, 2) -> (b * k, 2), y sus etiquetas (b, k) -> (b * k,)
            loss = F.cross_entropy(logits.reshape(-1, 2), y[idx].reshape(-1), weight=class_weight)
            loss.backward()  # calcula el gradiente de la pérdida respecto a cada peso
            if grad_clip_norm is not None:  # evita actualizaciones desmesuradas
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()  # actualiza los pesos en la dirección que reduce la pérdida
        epoch += 1

        # Fin de época: se evalúa en validación y se guarda la mejor versión
        score = auc_pr(data["y_val"], predict_scores(model, data["X_val"]))
        if score > best_score:
            best_score, epochs_without_improvement = score, 0
            best_state = copy.deepcopy(model.state_dict())  # copia de todos los pesos
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_state)  # vuelve a los pesos de la mejor época
    model.best_epoch = epoch - epochs_without_improvement
    return model

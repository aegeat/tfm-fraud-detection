"""Bucle de entrenamiento común a las redes (MLP y TabM).

Configuración del código oficial de TabM (ver docs/decisiones.md): AdamW, lotes
de 1024, recorte del gradiente a norma 1, entropía cruzada con dos salidas y
parada temprana con paciencia de 16 épocas. La parada temprana vigila el AUC-PR
de validación, como en los GBDT.

Conceptos de PyTorch que aparecen aquí (resumen; el detalle, en cada función):
- Tensor: el array de PyTorch. Como un array de numpy, pero puede vivir en la
  GPU y recuerda las operaciones hechas con él para calcular gradientes.
- Dispositivo (device): dónde están los tensores y el modelo, "cpu" o "cuda"
  (GPU). Modelo y datos tienen que estar en el mismo dispositivo.
- DataLoader: reparte los datos de train en lotes (batches) para cada época.
- Bucle de entrenamiento: por cada lote, predicción -> pérdida -> gradientes
  (backward) -> actualización de pesos (optimizer.step).
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

from src.metrics import auc_pr

BATCH_SIZE = 1024
PATIENCE = 16  # épocas sin mejorar el AUC-PR de validación antes de parar
GRAD_CLIP_NORM = 1.0
EVAL_BATCH_SIZE = 32768  # al predecir no hay gradientes: caben lotes mucho mayores


def get_device():
    """GPU si hay una disponible (Kaggle), CPU si no (local).

    El mismo código funciona en los dos sitios: nada depende de Kaggle.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(split, device):
    """Pasa un NNSplit (arrays de numpy) a tensores en el dispositivo.

    Los datos de BAF caben de sobra en memoria (y en la GPU), así que se mueven
    una sola vez, al principio, y no lote a lote.
    """
    x_num = torch.as_tensor(split.X_num, device=device)
    x_cat = torch.as_tensor(split.X_cat, device=device)
    return x_num, x_cat


def make_train_loader(x_num, x_cat, y, seed):
    """DataLoader que devuelve lotes barajados de (x_num, x_cat, y).

    - TensorDataset junta varios tensores con el mismo número de filas.
    - RandomSampler baraja los índices de las filas en cada época; el generador
      con semilla hace que el barajado sea reproducible.
    - BatchSampler agrupa esos índices de 1024 en 1024. Con `batch_size=None`, el
      DataLoader pide al dataset el lote entero de una vez (una sola indexación por
      lote), mucho más rápido que pedir las filas una a una y juntarlas.
    - No se usan procesos auxiliares (num_workers=0): los datos ya están en memoria
      y así se evitan los problemas del multiproceso en Windows.
    """
    dataset = TensorDataset(x_num, x_cat, y)
    generator = torch.Generator().manual_seed(seed)
    sampler = BatchSampler(RandomSampler(dataset, generator=generator), BATCH_SIZE, drop_last=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None)


@torch.no_grad()  # al predecir no hacen falta gradientes: ahorra memoria y tiempo
def predict_scores(model, split):
    """Probabilidad de fraude de cada fila de un NNSplit, como array de numpy."""
    device = next(model.parameters()).device
    x_num, x_cat = to_tensors(split, device)
    model.eval()  # modo evaluación: desactiva el dropout
    scores = []
    for start in range(0, len(x_num), EVAL_BATCH_SIZE):
        logits = model(x_num[start : start + EVAL_BATCH_SIZE], x_cat[start : start + EVAL_BATCH_SIZE])
        # dos salidas (legítimo, fraude) -> softmax -> probabilidad de la clase 1
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
    return torch.cat(scores).numpy()


def make_optimizer(model, lr, weight_decay, no_decay_modules=()):
    """AdamW sin weight decay en los sesgos ni en los módulos de `no_decay_modules`.

    El weight decay empuja los pesos hacia 0 (regularización). El código oficial
    de TabM no lo aplica a los sesgos ni a los embeddings, y aquí se hace igual.
    """
    no_decay = {id(p) for m in no_decay_modules for p in m.parameters()}
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if name.endswith("bias") or id(param) in no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def train_nn(model, data, params, seed, no_decay_modules=(), max_epochs=None):
    """Entrena `model` con train y para cuando el AUC-PR de validación no mejora.

    Devuelve el modelo con los pesos de la mejor época. `max_epochs` solo se usa
    en los tests; en la búsqueda no hay límite, como en el código oficial.
    """
    device = get_device()
    model.to(device)  # mueve todos los pesos del modelo al dispositivo

    x_num, x_cat = to_tensors(data["X_train"], device)
    y = torch.tensor(data["y_train"], dtype=torch.long, device=device)  # copia
    loader = make_train_loader(x_num, x_cat, y, seed)

    optimizer = make_optimizer(model, params["lr"], params["weight_decay"], no_decay_modules)
    # Peso de la clase positiva: cada fraude cuenta como `pos_weight` legítimos
    class_weight = torch.tensor([1.0, params["pos_weight"]], device=device)

    best_score, best_state, epochs_without_improvement = -np.inf, None, 0
    epoch = 0
    while max_epochs is None or epoch < max_epochs:
        model.train()  # modo entrenamiento: activa el dropout
        for batch_num, batch_cat, batch_y in loader:
            optimizer.zero_grad()  # borra los gradientes del lote anterior
            logits = model(batch_num, batch_cat)  # predicción (forward)
            loss = F.cross_entropy(logits, batch_y, weight=class_weight)
            loss.backward()  # calcula el gradiente de la pérdida respecto a cada peso
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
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

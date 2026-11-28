"""MLP con embeddings lineales por tramos (modelo de referencia; no entra en el contraste).

Implementación propia de la arquitectura del código oficial de TabM con
arch_type="plain": embeddings de numéricas -> concatenar con el one-hot de X_cat
-> bloques Lineal-ReLU-Dropout -> capa lineal de salida con dos neuronas.
Los embeddings de numéricas son los del paquete oficial `rtdl_num_embeddings`,
los mismos que usa TabM. Ver docs/decisiones.md.
"""
import torch
import torch.nn.functional as F
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
from torch import nn

from src.models.common import suggest_optional_loguniform, suggest_optional_uniform, suggest_pos_weight
from src.models.nn_training import predict_scores, train_nn
from src.preprocessing import prepare_nn as prepare  # noqa: F401 (parte de la interfaz)

DEFAULT_PARAMS = {
    "lr": 3e-4,
    "weight_decay": 0.0,
    "n_blocks": 3,
    "d_block": 256,
    "dropout": 0.1,
    "d_embedding": 16,
    "n_bins": 48,
    "pos_weight": 1.0,
}


class MLP(nn.Module):
    """Red neuronal. En PyTorch un modelo es una clase que hereda de nn.Module:
    en __init__ se crean las capas (con sus pesos) y en forward se dice cómo
    pasan los datos por ellas."""

    def __init__(self, bins, cat_cardinalities, d_embedding, n_blocks, d_block, dropout):
        super().__init__()
        # Cada numérica -> vector de d_embedding valores (versión "B", sin ReLU final,
        # como el código oficial de TabM)
        self.num_embeddings = PiecewiseLinearEmbeddings(bins, d_embedding, activation=False, version="B")
        self.cat_cardinalities = cat_cardinalities

        d_in = len(bins) * d_embedding + sum(cat_cardinalities)
        layers = []
        for i in range(n_blocks):
            layers += [nn.Linear(d_in if i == 0 else d_block, d_block), nn.ReLU(), nn.Dropout(dropout)]
        self.blocks = nn.Sequential(*layers)  # aplica las capas en orden
        self.output = nn.Linear(d_block, 2)  # dos salidas: legítimo y fraude

    def forward(self, x_num, x_cat):
        x_num = self.num_embeddings(x_num).flatten(1)  # (lote, n_num, d) -> (lote, n_num * d)
        x_cat = torch.cat(
            [F.one_hot(x_cat[:, i], c) for i, c in enumerate(self.cat_cardinalities)], dim=1
        ).float()
        x = torch.cat([x_num, x_cat], dim=1)
        return self.output(self.blocks(x))  # "logits": puntuaciones antes del softmax


def suggest_params(trial):
    """Espacio de búsqueda del repositorio oficial de TabM (mlp-piecewiselinear,
    covtype2), más el peso de la clase positiva. Ver docs/decisiones.md."""
    return {
        "lr": trial.suggest_float("lr", 3e-5, 1e-3, log=True),
        "weight_decay": suggest_optional_loguniform(trial, "weight_decay", 1e-4, 1e-1),
        "n_blocks": trial.suggest_int("n_blocks", 1, 5),
        "d_block": trial.suggest_int("d_block", 64, 1024, step=16),
        "dropout": suggest_optional_uniform(trial, "dropout", 0.0, 0.5),
        "d_embedding": trial.suggest_int("d_embedding", 8, 32, step=4),
        "n_bins": trial.suggest_int("n_bins", 2, 128),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed, max_epochs=None):
    """Crea el MLP y lo entrena. Los intervalos (bins) de los embeddings se
    calculan con los cuantiles de las numéricas de train."""
    torch.manual_seed(seed)  # misma semilla -> mismos pesos iniciales
    bins = compute_bins(torch.as_tensor(data["X_train"].X_num), n_bins=params["n_bins"])
    (cat_cardinalities,) = data["extra"]
    model = MLP(
        bins,
        cat_cardinalities,
        params["d_embedding"],
        params["n_blocks"],
        params["d_block"],
        params["dropout"],
    )
    return train_nn(model, data, params, seed, no_decay_modules=[model.num_embeddings], max_epochs=max_epochs)


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return predict_scores(model, X)

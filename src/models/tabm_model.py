"""TabM con embeddings lineales por tramos (contendiente de deep learning).

Implementación oficial: paquete `tabm` de sus autores. Configuración y espacio
de búsqueda de su repositorio (`paper/exp/tabm-piecewiselinear/covtype2`). Ver
docs/fuentes.md y docs/decisiones.md.

TabM es un ensamble eficiente de k = 32 MLP que comparten la mayor parte de los
pesos: cada submodelo tiene unos pocos parámetros propios que lo hacen distinto.
Se entrenan a la vez, cada uno con sus propios lotes, y la predicción final es
la media de las k probabilidades.
"""
import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
from tabm import TabM

from src.models.common import suggest_optional_loguniform, suggest_optional_uniform, suggest_pos_weight
from src.models.nn_training import predict_scores, train_nn
from src.preprocessing import prepare_nn as prepare  # noqa: F401 (parte de la interfaz)

K = 32  # número de submodelos (fijo en el código oficial)

DEFAULT_PARAMS = {
    "lr": 1e-3,
    "weight_decay": 0.0,
    "n_blocks": 2,
    "d_block": 256,
    "dropout": 0.1,
    "d_embedding": 16,
    "n_bins": 48,
    "pos_weight": 1.0,
}


def suggest_params(trial):
    """Espacio de búsqueda del repositorio oficial de TabM (tabm-piecewiselinear,
    covtype2), más el peso de la clase positiva. Ver docs/fuentes.md."""
    return {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": suggest_optional_loguniform(trial, "weight_decay", 1e-4, 1e-1),
        "n_blocks": trial.suggest_int("n_blocks", 1, 4),
        "d_block": trial.suggest_int("d_block", 64, 1024, step=16),
        "dropout": suggest_optional_uniform(trial, "dropout", 0.0, 0.5),
        "d_embedding": trial.suggest_int("d_embedding", 8, 32, step=4),
        "n_bins": trial.suggest_int("n_bins", 2, 128),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed, max_epochs=None):
    """Crea TabM con el paquete oficial y lo entrena con el bucle común."""
    torch.manual_seed(seed)  # misma semilla -> mismos pesos iniciales
    bins = compute_bins(torch.as_tensor(data["X_train"].X_num), n_bins=params["n_bins"])
    (cat_cardinalities,) = data["extra"]
    model = TabM.make(
        n_num_features=data["X_train"].X_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_out=2,  # dos salidas (legítimo, fraude), como el código oficial
        num_embeddings=PiecewiseLinearEmbeddings(bins, params["d_embedding"], activation=False, version="B"),
        n_blocks=params["n_blocks"],
        d_block=params["d_block"],
        dropout=params["dropout"],
        k=K,
        arch_type="tabm",
    )
    return train_nn(model, data, params, seed, max_epochs=max_epochs)


def predict(model, X):
    """Puntuación de cada fila: media de las probabilidades de los k submodelos."""
    return predict_scores(model, X)

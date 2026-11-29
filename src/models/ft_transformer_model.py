"""FT-Transformer (contendiente de deep learning).

Implementación oficial: paquete `rtdl_revisiting_models` de sus autores.
Configuración y espacio de búsqueda del repositorio original del artículo
(`output/covtype/ft_transformer/tuning/0.toml`). Ver docs/fuentes.md.

Cada variable de una fila se convierte en un token (un vector de `d_block`
valores): las continuas con una capa lineal propia y las discretas (X_cat) con
embeddings. Se añade un token [CLS] y los bloques de atención dejan que cada
token "mire" a los demás. La representación final del [CLS] da la predicción.
"""
import torch
from rtdl_revisiting_models import FTTransformer

from src.models.common import suggest_pos_weight
from src.models.nn_training import predict_scores, train_nn
from src.preprocessing import prepare_nn as prepare  # noqa: F401 (parte de la interfaz)

N_HEADS = 8  # cabezas de atención (fijo en la configuración original)
FFN_D_HIDDEN_MULTIPLIER = 4 / 3  # tamaño de la red interna con ReGLU (fijo)
# Lote de evaluación del código original (eval_batch_size = 8192). La atención entre
# los 36 tokens de cada fila ocupa mucha memoria: con 32.768 filas no cabe en una T4.
EVAL_BATCH_SIZE = 8192

DEFAULT_PARAMS = {  # los valores por defecto del paquete con 3 bloques
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "n_blocks": 3,
    "d_block": 192,
    "attention_dropout": 0.2,
    "ffn_dropout": 0.1,
    "pos_weight": 1.0,
}


def suggest_params(trial):
    """Espacio de búsqueda del repositorio original de FT-Transformer (covtype),
    más el peso de la clase positiva. `d_block` (su `d_token`) va de 8 en 8 para
    ser múltiplo del número de cabezas, como su distribución '$d_token'."""
    return {
        "lr": trial.suggest_float("lr", 3e-5, 3e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "n_blocks": trial.suggest_int("n_blocks", 1, 6),
        "d_block": trial.suggest_int("d_block", 64, 512, step=N_HEADS),
        "attention_dropout": trial.suggest_float("attention_dropout", 0.0, 0.5),
        "ffn_dropout": trial.suggest_float("ffn_dropout", 0.0, 0.5),
        "pos_weight": suggest_pos_weight(trial),
    }


def train(params, data, seed, max_epochs=None):
    """Crea FT-Transformer con el paquete oficial y lo entrena con el bucle común,
    sin recorte de gradiente (el código original no lo usa)."""
    torch.manual_seed(seed)  # misma semilla -> mismos pesos iniciales
    (cat_cardinalities,) = data["extra"]
    model = FTTransformer(
        n_cont_features=data["X_train"].X_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_out=2,  # dos salidas (legítimo, fraude), como MLP y TabM
        n_blocks=params["n_blocks"],
        d_block=params["d_block"],
        attention_n_heads=N_HEADS,
        attention_dropout=params["attention_dropout"],
        ffn_d_hidden=None,
        ffn_d_hidden_multiplier=FFN_D_HIDDEN_MULTIPLIER,
        ffn_dropout=params["ffn_dropout"],
        residual_dropout=0.0,
    )
    model.eval_batch_size = EVAL_BATCH_SIZE
    return train_nn(model, data, params, seed, grad_clip_norm=None, max_epochs=max_epochs)


def predict(model, X):
    """Puntuación de cada fila: probabilidad de fraude según el modelo."""
    return predict_scores(model, X)

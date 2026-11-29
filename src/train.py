"""Entrena un modelo con sus hiperparámetros por defecto y lo evalúa en validación.

    python -m src.train --config configs/local.yaml --model logreg
    python -m src.train --config configs/kaggle.yaml --model tabm --max-epochs 1

Sirve para comprobar el pipeline de punta a punta y medir costes. No toca el test.
`--max-epochs` (solo redes) limita el entrenamiento, para medir el tiempo por
época sin entrenar hasta la parada temprana.
"""
import argparse
import time

from src.config import load_config
from src.data import load_data, missing_to_nan, split_by_month
from src.metrics import auc_pr, fpr_ratio, recall_at_threshold, threshold_at_fpr
from src.models import MODELS, prepare_data
from src.search import environment_info

AGE_THRESHOLD = 50  # atributo protegido: customer_age >= 50 (ver docs/datos.md)


def validation_metrics(y_val, scores, older):
    """Métricas en validación, con el umbral al 5 % de FPR fijado en validación."""
    threshold = threshold_at_fpr(y_val, scores)
    return {
        "recall_at_5fpr": recall_at_threshold(y_val, scores, threshold),
        "auc_pr": auc_pr(y_val, scores),
        "fpr_ratio_age": fpr_ratio(y_val, scores, threshold, older),
        "threshold": threshold,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=None, help="Solo redes: máximo de épocas")
    args = parser.parse_args()

    train, val, test = split_by_month(missing_to_nan(load_data(load_config(args.config))))
    data = prepare_data(args.model, train, val, test)

    module = MODELS[args.model]
    start = time.perf_counter()
    extra = {} if args.max_epochs is None else {"max_epochs": args.max_epochs}
    model = module.train(module.DEFAULT_PARAMS, data, args.seed, **extra)
    elapsed = time.perf_counter() - start

    scores = module.predict(model, data["X_val"])
    older = (val["customer_age"] >= AGE_THRESHOLD).to_numpy()
    print(f"{args.model} · entrenamiento: {elapsed:.1f} s · {environment_info()}")
    if hasattr(model, "best_epoch"):  # redes: épocas hechas y mejor época
        print(f"  mejor época: {model.best_epoch}")
    for name, value in validation_metrics(data["y_val"], scores, older).items():
        print(f"  {name}: {value:.4f}")

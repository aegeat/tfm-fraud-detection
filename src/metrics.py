"""Métricas de evaluación. Convención: puntuación >= umbral se marca como fraude."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve

TARGET_FPR = 0.05


def threshold_at_fpr(y_true, scores, target_fpr=TARGET_FPR):
    """Umbral cuyo FPR es el mayor estrictamente por debajo de `target_fpr`.

    Replica el código oficial de BAF (ver docs/datos.md). Si varios umbrales dan
    ese mismo FPR, se toma el menor, que es el de mayor recall.
    `drop_intermediate=False` conserva todos los escalones de la curva ROC, para
    no saltarse el FPR exacto que buscamos.
    """
    fprs, _, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    best_fpr = fprs[fprs < target_fpr].max()
    return np.min(thresholds[fprs == best_fpr])


def recall_at_threshold(y_true, scores, threshold):
    """Fracción de fraudes con puntuación >= umbral."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    return np.mean(scores[y_true == 1] >= threshold)


def fpr_at_threshold(y_true, scores, threshold):
    """Fracción de legítimos con puntuación >= umbral."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    return np.mean(scores[y_true == 0] >= threshold)


def auc_pr(y_true, scores):
    """AUC-PR calculado como average precision (escalones, sin interpolar).

    No se usa la regla del trapecio: interpolar linealmente en el espacio
    precisión-recall es optimista, sobre todo con clases muy desbalanceadas.
    """
    return average_precision_score(y_true, scores)


def fpr_ratio(y_true, scores, threshold, group):
    """Cociente de FPR entre dos grupos: el menor entre el mayor (1 = paridad).

    `group` es un vector booleano (p. ej. customer_age >= 50). Misma definición
    que el código oficial de BAF (ver docs/datos.md).
    """
    y_true, scores, group = np.asarray(y_true), np.asarray(scores), np.asarray(group)
    fpr_a = fpr_at_threshold(y_true[group], scores[group], threshold)
    fpr_b = fpr_at_threshold(y_true[~group], scores[~group], threshold)
    return min(fpr_a, fpr_b) / max(fpr_a, fpr_b)


def _logit(scores, eps=1e-6):
    """Logit de una probabilidad. Se recorta para evitar infinitos con 0 o 1
    exactos (Random Forest los produce)."""
    p = np.clip(np.asarray(scores, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(y_true, scores):
    """Ajusta Platt scaling: regresión logística sin regularizar sobre el logit.

    Se ajusta con validación. Aprende 2 parámetros (escala y desplazamiento del
    logit), justo la deformación que introduce el peso de la clase positiva.
    """
    return LogisticRegression(C=np.inf).fit(_logit(scores), y_true)


def calibrate(calibrator, scores):
    """Probabilidades calibradas. Conserva el orden de las puntuaciones."""
    return calibrator.predict_proba(_logit(scores))[:, 1]


def brier(y_true, probs):
    """Brier score: error cuadrático medio entre probabilidad y resultado."""
    return brier_score_loss(y_true, probs)


def log_loss(y_true, probs, eps=1e-6):
    """Log-loss (entropía cruzada binaria media). Las probabilidades se recortan a
    [eps, 1 - eps], como en `_logit`, para que un 0 o un 1 exactos (Random Forest)
    no den infinito."""
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

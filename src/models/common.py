"""Constantes compartidas por los modelos con parada temprana (ver docs/decisiones.md)."""

MAX_ROUNDS = 2000  # máximo de árboles; la parada temprana suele cortar mucho antes
PATIENCE = 50  # rondas sin mejorar el AUC-PR de validación antes de parar

"""Separa un archivo SQLite con varios estudios de Optuna en un archivo por estudio
(`<estudio>.db`, p. ej. `mlp_seed0.db`), el formato que usa `src/search.py`. Uso:

    python -m src.split_studies results/optuna/mlp.db
    python -m src.split_studies copia.db ft_transformer_seed0 --out-dir results/optuna

Sin nombres de estudio, copia todos. Se copian los intentos tal cual (estado,
valores, atributos y fechas). Nunca sobrescribe: si el archivo de destino ya
existe, se detiene.
"""
import argparse
from pathlib import Path

import optuna


def split_studies(db_path, study_names=None, out_dir=None):
    """Copia cada estudio de `db_path` a `out_dir/<estudio>.db` y devuelve las rutas."""
    db_path = Path(db_path)
    out_dir = Path(out_dir) if out_dir else db_path.parent
    source = f"sqlite:///{db_path.as_posix()}"
    if study_names is None:
        study_names = [s.study_name for s in optuna.get_all_study_summaries(source)]

    targets = [out_dir / f"{name}.db" for name in study_names]
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        raise FileExistsError(f"Ya existen, no se sobrescriben: {existing}")

    for name, target in zip(study_names, targets):
        optuna.copy_study(
            from_study_name=name, from_storage=source, to_storage=f"sqlite:///{target.as_posix()}"
        )
    return targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db_path")
    parser.add_argument("studies", nargs="*", help="Estudios a copiar (por defecto, todos)")
    parser.add_argument("--out-dir", help="Carpeta de destino (por defecto, la del archivo)")
    args = parser.parse_args()

    for target in split_studies(args.db_path, args.studies or None, args.out_dir):
        study = optuna.load_study(study_name=target.stem, storage=f"sqlite:///{target.as_posix()}")
        completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
        print(f"{target}: {len(study.trials)} intentos ({len(completed)} completos)")

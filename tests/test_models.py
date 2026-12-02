"""Tests de la interfaz común de los modelos (src/models)."""
import numpy as np
import optuna
import torch
import pandas as pd
import pytest

from src.models import MODELS, prepare_data
from src.search import run_search
from src.preprocessing import BINARY_COLUMNS, CATEGORICAL_COLUMNS, MISSING_COLUMNS, TARGET


@pytest.fixture(autouse=True)
def short_patience(monkeypatch):
    """En los tests las redes paran tras 2 épocas sin mejorar (16 en la búsqueda
    real) y como mucho a las 5 (sin límite en la real): solo se comprueba que el
    código funciona, no que el modelo sea bueno."""
    monkeypatch.setattr("src.models.nn_training.PATIENCE", 2)
    monkeypatch.setattr("src.models.nn_training.MAX_EPOCHS", 5)


def make_frame(n, seed):
    """DataFrame sintético con las columnas que usa el preprocesado."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"month": 0, "device_fraud_count": 0, "income": rng.normal(size=n)})
    for col in MISSING_COLUMNS:
        df[col] = rng.normal(size=n)
    df.loc[0, MISSING_COLUMNS[0]] = np.nan
    for col in BINARY_COLUMNS:
        df[col] = rng.integers(0, 2, n)
    for col in CATEGORICAL_COLUMNS:
        df[col] = rng.choice(["A", "B", "C"], n)
    df[TARGET] = (df["income"] + rng.normal(size=n) > 1).astype(int)  # depende de income
    return df


@pytest.mark.parametrize("name", MODELS)
def test_model_follows_common_interface(name):
    module = MODELS[name]
    for attr in ("prepare", "train", "predict", "DEFAULT_PARAMS"):
        assert hasattr(module, attr), f"{name} no tiene {attr}"

    data = prepare_data(name, make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    model = module.train(module.DEFAULT_PARAMS, data, seed=0)
    scores = module.predict(model, data["X_val"])

    assert scores.shape == (100,)
    assert np.all((scores >= 0) & (scores <= 1))
    # el modelo aprende algo: puntúa más alto a los fraudes que a los legítimos
    assert scores[data["y_val"] == 1].mean() > scores[data["y_val"] == 0].mean()


@pytest.mark.parametrize("name", MODELS)
def test_search_runs_and_resumes(name, tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data(name, make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    storage = f"sqlite:///{(tmp_path / 'study').as_posix()}.db"

    study = run_search(name, data, n_trials=2, seed=0, storage=storage)
    assert len(study.trials) == 2
    trial = study.best_trial
    assert 0 <= trial.value <= 1
    assert trial.user_attrs["train_seconds"] > 0
    assert "pos_weight" in trial.user_attrs["params"]
    # ningún indicador auxiliar ("use_...") se cuela en los hiperparámetros del modelo
    assert not any(key.startswith("use_") for key in trial.user_attrs["params"])

    # al relanzar con el mismo almacenamiento continúa: solo añade el intento que falta
    study = run_search(name, data, n_trials=3, seed=0, storage=storage)
    assert len(study.trials) == 3


def test_tabm_batches_are_independent_per_submodel():
    from src.models.nn_training import iterate_batches

    batches = iterate_batches(2500, 4, torch.Generator().manual_seed(0))
    assert batches[0].shape == (1024, 4) and batches[-1].shape == (2500 - 2048, 4)
    full = torch.cat(batches)  # (2500, 4)
    for j in range(4):  # cada submodelo ve todas las filas exactamente una vez
        assert sorted(full[:, j].tolist()) == list(range(2500))
    assert not torch.equal(full[:, 0], full[:, 1])  # en órdenes distintos


def test_no_weight_decay_on_biases_and_linear_embeddings():
    from src.models.nn_training import make_optimizer

    data = prepare_data("mlp", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    model = MODELS["mlp"].train(MODELS["mlp"].DEFAULT_PARAMS, data, seed=0, max_epochs=1)
    decay, no_decay = make_optimizer(model, lr=1e-3, weight_decay=0.1).param_groups
    no_decay_ids = {id(p) for p in no_decay["params"]}
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(names[i].endswith("bias") or "linear0" in names[i] for i in no_decay_ids)
    assert id(model.num_embeddings.linear0.weight) in no_decay_ids  # LinearEmbeddings (versión "B")
    assert id(model.num_embeddings.linear.weight) not in no_decay_ids  # parte por tramos: con decay
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_ft_transformer_uses_official_parameter_groups():
    from src.models.nn_training import make_optimizer

    data = prepare_data("ft_transformer", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    model = MODELS["ft_transformer"].train(MODELS["ft_transformer"].DEFAULT_PARAMS, data, seed=0, max_epochs=1)
    decay, no_decay = make_optimizer(model, lr=1e-4, weight_decay=0.1).param_groups
    names = {id(p): n for n, p in model.named_parameters()}
    no_decay_names = [names[id(p)] for p in no_decay["params"]]
    assert no_decay["weight_decay"] == 0.0 and decay["weight_decay"] == 0.1
    assert any(n.startswith("cat_embeddings") for n in no_decay_names)  # embeddings sin decay
    assert all("embeddings" not in names[id(p)] for p in decay["params"])


def test_search_records_environment(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data("logreg", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    study = run_search("logreg", data, n_trials=1, seed=0)
    env = study.trials[0].user_attrs["environment"]
    assert env["torch"] and env["python"] and "gpu" in env
    assert env["cpu"]  # modelo de CPU (la máquina puede cambiar entre sesiones)


def test_search_repeats_failed_trials(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data("logreg", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    storage = f"sqlite:///{(tmp_path / 'study').as_posix()}.db"
    study = optuna.create_study(study_name="logreg_seed0", direction="maximize", storage=storage)
    failed = study.ask()
    study.tell(failed, state=optuna.trial.TrialState.FAIL)  # simula un intento fallido

    study = run_search("logreg", data, n_trials=2, seed=0, storage=storage)
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    assert len(completed) == 2  # el fallido no cuenta: se hacen 2 completos


def test_resumed_search_does_not_repeat_params(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data("logreg", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    storage = f"sqlite:///{(tmp_path / 'study').as_posix()}.db"
    run_search("logreg", data, n_trials=2, seed=0, storage=storage)
    study = run_search("logreg", data, n_trials=4, seed=0, storage=storage)  # reanuda
    values = [t.params["C"] for t in study.trials]
    assert len(values) == 4 and len(set(values)) == 4  # sin repeticiones
    assert study.sampler._n_startup_trials == 20  # también tras reanudar


def test_one_study_file_per_model_and_seed(tmp_path):
    from src.search import study_path

    assert study_path(tmp_path, "mlp", 2) == tmp_path / "mlp_seed2.db"
    assert study_path(tmp_path, "mlp", 0, sample_frac=0.1) == tmp_path / "mlp_seed0_frac0.1.db"


def test_split_studies_copies_each_seed_to_its_own_file(tmp_path):
    from src.split_studies import split_studies

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data("logreg", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    combined = f"sqlite:///{(tmp_path / 'logreg.db').as_posix()}"  # formato antiguo: varias semillas
    run_search("logreg", data, n_trials=2, seed=0, storage=combined)
    run_search("logreg", data, n_trials=3, seed=1, storage=combined)

    out_dir = tmp_path / "split"
    out_dir.mkdir()
    targets = split_studies(tmp_path / "logreg.db", out_dir=out_dir)
    assert sorted(t.name for t in targets) == ["logreg_seed0.db", "logreg_seed1.db"]

    original = optuna.load_study(study_name="logreg_seed1", storage=combined)
    copy = optuna.load_study(study_name="logreg_seed1", storage=f"sqlite:///{(out_dir / 'logreg_seed1.db').as_posix()}")
    assert [t.value for t in copy.trials] == [t.value for t in original.trials]
    assert copy.trials[0].user_attrs["train_seconds"] == original.trials[0].user_attrs["train_seconds"]
    assert copy.trials[0].datetime_start == original.trials[0].datetime_start

    # nunca sobrescribe
    with pytest.raises(FileExistsError):
        split_studies(tmp_path / "logreg.db", ["logreg_seed0"], out_dir=out_dir)


def test_best_so_far_is_running_maximum_in_trial_order(tmp_path):
    from src.figures import best_so_far

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    for value in (0.3, 0.5, 0.4, 0.6):
        study.add_trial(optuna.trial.create_trial(value=value))
    running = study.ask()  # un intento sin terminar no cuenta
    assert list(best_so_far(study)) == [0.3, 0.5, 0.5, 0.6]
    study.tell(running, state=optuna.trial.TrialState.FAIL)


@pytest.mark.parametrize("name", ["logreg", "mlp"])  # un modelo joblib y una red
def test_final_evaluation_saves_runs_and_resumes(name, tmp_path):
    import json

    from src.evaluate import evaluate_model

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = prepare_data(name, make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    study_dir = tmp_path / "optuna"
    study_dir.mkdir()
    for search_seed in (0, 1, 2):
        storage = f"sqlite:///{(study_dir / f'{name}_seed{search_seed}.db').as_posix()}"
        run_search(name, data, n_trials=1, seed=search_seed, storage=storage)

    out_dir = tmp_path / "final"
    written = evaluate_model(name, data, study_dir, out_dir, "ESP", seeds=(100,))
    assert len(written) == 3  # 3 configuraciones × 1 semilla

    record = json.loads(written[0].read_text(encoding="utf-8"))
    assert record["seed"] == 100 and record["search_seed"] in (0, 1, 2)
    assert record["train_seconds"] > 0 and record["energy_kwh"]["total"] >= 0
    assert (out_dir / "models" / record["model_file"]).exists()
    scores = np.load(out_dir / "predictions" / f"{written[0].stem}.npz")
    assert scores["val"].shape == (100,) and scores["test"].shape == (100,)

    # al relanzar no repite nada
    assert evaluate_model(name, data, study_dir, out_dir, "ESP", seeds=(100,)) == []


def test_ft_transformer_uses_smaller_eval_batch():
    data = prepare_data("ft_transformer", make_frame(300, 0), make_frame(100, 1), make_frame(100, 2))
    model = MODELS["ft_transformer"].train(MODELS["ft_transformer"].DEFAULT_PARAMS, data, seed=0, max_epochs=1)
    assert model.eval_batch_size == 8192

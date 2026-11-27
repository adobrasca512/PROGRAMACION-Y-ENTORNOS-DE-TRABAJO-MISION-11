import pytest

from src import train as train_module


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv('MLFLOW_TRACKING_URI', f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(train_module, 'MODEL_PATH', tmp_path / 'models' / 'model.joblib')
    monkeypatch.chdir(tmp_path)  # los artefactos MLflow van a tmp_path/mlruns
    return tmp_path


def test_quality_gate_pass_saves_model(isolated):
    accuracy = train_module.train(threshold=0.80)
    assert accuracy >= 0.80
    assert (isolated / 'models' / 'model.joblib').exists()


def test_quality_gate_fail_does_not_promote_model(isolated):
    with pytest.raises(SystemExit, match='Quality gate FAIL'):
        train_module.train(threshold=1.01)
    assert not (isolated / 'models' / 'model.joblib').exists()

import pytest

from ml_practice.data import load_toy, split
from ml_practice.model import build_model
from ml_practice.train import run


def test_load_toy_shapes():
    X, y = load_toy("iris")
    assert X.shape == (150, 4)
    assert len(y) == 150


def test_load_toy_unknown():
    with pytest.raises(ValueError):
        load_toy("nope")


def test_split_is_stratified():
    X, y = load_toy("iris")
    _, X_test, _, y_test = split(X, y, test_size=0.2, seed=0)
    assert len(X_test) == 30
    assert y_test.value_counts().nunique() == 1  # 10 per class


def test_build_model_unknown():
    with pytest.raises(ValueError):
        build_model("nope")


def test_run_end_to_end(tmp_path):
    cfg = {
        "seed": 0,
        "data": {"dataset": "iris", "test_size": 0.2},
        "features": {"scale": True},
        "model": {"name": "logistic_regression", "params": {"max_iter": 500}},
        "output": {"model_path": str(tmp_path / "m.joblib")},
    }
    metrics = run(cfg)
    assert metrics["accuracy"] > 0.8
    assert (tmp_path / "m.joblib").exists()

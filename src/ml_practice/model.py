"""Model definitions."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def build_model(name: str, params: dict | None = None, seed: int | None = None):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    params = dict(params or {})
    if seed is not None:
        params.setdefault("random_state", seed)
    return MODELS[name](**params)

"""Feature engineering."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor(scale: bool = True) -> list[tuple[str, object]]:
    """Return pipeline steps for preprocessing."""
    steps: list[tuple[str, object]] = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def make_pipeline(model, scale: bool = True) -> Pipeline:
    return Pipeline([*build_preprocessor(scale), ("model", model)])

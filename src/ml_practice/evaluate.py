"""Evaluation helpers."""

from sklearn.metrics import accuracy_score, f1_score


def evaluate(model, X, y) -> dict[str, float]:
    preds = model.predict(X)
    return {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro"),
    }

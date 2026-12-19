"""Training entry point.

Usage:
    uv run train                              # uses configs/default.yaml
    uv run train --config configs/my-exp.yaml
"""

import argparse
from pathlib import Path

import joblib

from ml_practice.data import load_toy, split
from ml_practice.evaluate import evaluate
from ml_practice.features import make_pipeline
from ml_practice.model import build_model
from ml_practice.utils import CONFIGS_DIR, PROJECT_ROOT, load_config, set_seed


def run(cfg: dict) -> dict[str, float]:
    seed = cfg["seed"]
    set_seed(seed)

    X, y = load_toy(cfg["data"]["dataset"])
    X_train, X_test, y_train, y_test = split(X, y, cfg["data"]["test_size"], seed)

    model = build_model(cfg["model"]["name"], cfg["model"].get("params"), seed)
    pipe = make_pipeline(model, scale=cfg["features"]["scale"])
    pipe.fit(X_train, y_train)

    metrics = evaluate(pipe, X_test, y_test)

    out = Path(cfg["output"]["model_path"])
    out = out if out.is_absolute() else PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a model from a YAML config.")
    parser.add_argument("--config", default=str(CONFIGS_DIR / "default.yaml"))
    args = parser.parse_args()

    metrics = run(load_config(args.config))
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()

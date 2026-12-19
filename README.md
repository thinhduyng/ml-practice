# Machine Learning Lab

> A structured workspace for machine learning experiments, notebooks, reusable pipelines, and study notes.

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9?logo=uv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Built on a reproducible `uv` + `src/` layout loosely adapted from [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/), pairing exploratory Jupyter notebooks with config-driven training scripts and tests.

## Setup

```bash
uv sync                 # create .venv and install everything
uv run train            # train with configs/default.yaml
uv run pytest           # run tests
uv run ruff check .     # lint
uv run jupyter lab      # notebooks (ml_practice is importable)
```

## Layout

```
data/
  raw/            # original data, never edit (gitignored)
  interim/        # intermediate, half-processed (gitignored)
  processed/      # ready to train (gitignored)
notebooks/        # numbered: 01-eda.ipynb, 02-baseline.ipynb, ...
configs/          # YAML configs for hyperparameters / paths
src/ml_practice/
  data.py         # loading & cleaning
  features.py     # feature engineering / preprocessing pipeline
  model.py        # model registry
  train.py        # training entry point (`uv run train`)
  evaluate.py     # metrics
  utils.py        # paths, config loading, seeding
tests/            # tests for data functions, output shapes, ...
models/           # trained models (gitignored)
reports/figures/  # saved plots (gitignored)
notes/            # study notes (markdown)
```

## Workflow

1. Explore in a new notebook (`notebooks/NN-topic.ipynb`).
2. Move reusable code into `src/ml_practice/`.
3. Add a config in `configs/` and run `uv run train --config configs/<exp>.yaml`.
4. Add deps with `uv add <pkg>` (or `uv add --dev <pkg>` for tooling).

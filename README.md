<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./img/banner-light.png">
    <img width="544" src="./img/banner-light.png" alt="Kaggle Notebooks: From raw datasets to calibrated ML models">
  </picture>
</div>

<p align="center">
    <a href="#-code-quick-access">Code quick access</a>
    &nbsp; • &nbsp;
    <a href="#-getting-started">Getting started</a>
    &nbsp; • &nbsp;
    <a href="#-notebook-sync--checks">Notebook sync &amp; checks</a>
    &nbsp; • &nbsp;
    <a href="#-techframeworks-used">Tech/frameworks used</a>
    &nbsp; • &nbsp;
    <a href="#-license">License</a>
</p>

<p align="center">
    <img src="https://img.shields.io/github/languages/count/2n3g5c9/kaggle-notebooks.svg?style=flat" alt="languages-badge"/>
    <img src="https://img.shields.io/github/license/2n3g5c9/kaggle-notebooks" alt="license-badge">
    <img src="https://img.shields.io/github/repo-size/2n3g5c9/kaggle-notebooks" alt="repo-size-badge">
    <img src="https://img.shields.io/github/last-commit/2n3g5c9/kaggle-notebooks" alt="last-commit-badge">
    <img src="https://img.shields.io/github/issues-raw/2n3g5c9/kaggle-notebooks" alt="open-issues-badge">
</p>

## 🚀 Code quick access

- [Titanic: Machine Learning from Disaster](./titanic-machine-learning-from-disaster/notebook/titanic-a-pragmatic-approach.ipynb) ([`.py`](./titanic-machine-learning-from-disaster/notebook/titanic-a-pragmatic-approach.py))

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/example-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./img/example-light.png">
    <img width="760" src="./img/example-light.png" alt="Titanic Stage-2 Hierarchical GLMM subgroup error shift and Mondrian conformal prediction sets">
  </picture>
</div>

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)** (or enter the pinned Nix shell via [`flake.nix`](./flake.nix) / `direnv allow`, which provides `uv`, `just`, and OpenMP runtime support on macOS). `uv` manages the pinned **Python 3.14** runtime ([`.python-version`](./.python-version)) and locked dependencies ([`uv.lock`](./uv.lock)).

> **Note:** Python is pinned to `3.14` because `catboost` prebuilt wheels currently top out at CPython 3.14.

### Installation

```bash
git clone https://github.com/2n3g5c9/kaggle-notebooks
cd kaggle-notebooks
uv sync --locked
uv run prek install
```

### Usage

Launch **JupyterLab** (configured via [`.jupyter/`](./.jupyter)) from the repository root:

```bash
just lab
# or without just:
JUPYTER_CONFIG_PATH=.jupyter uv run jupyter lab
```

To download Kaggle competition datasets from inside a notebook, configure your Kaggle API credentials in `~/.kaggle/kaggle.json` or `KAGGLE_API_TOKEN`. Downloaded CSVs are cached locally as gitignored `zstd`-compressed Parquet files under each competition's `input/` directory.

## 🛠️ Notebook sync & checks

Each `.ipynb` notebook is paired with a `py:percent` `.py` file via **[Jupytext](https://jupytext.readthedocs.io/)**. JupyterLab syncs on save; outside JupyterLab, run `just sync` (or `uv run python scripts/jupytext_sync.py --sync`). A `prek` pre-commit hook checks that both files stay in sync and staged together, and CI runs `--check` in read-only mode.

Common [`justfile`](./justfile) recipes (`just` lists all):

```bash
just setup       # Sync environment and install prek hooks
just lab         # Launch JupyterLab
just sync        # Sync paired .ipynb / .py files and format code cells
just test        # Run headless plotting & theme tests (pytest -W error)
just check       # Run sync-check, ruff lint/format, ty, pytest, and uv audit
just hooks       # Run all prek hooks across tracked files
```

## 🪄 Tech/frameworks used

- [Python 3.14](https://www.python.org/) & [uv](https://docs.astral.sh/uv/): Python runtime, dependency locking, and `uv audit`.
- [JupyterLab 4](https://jupyter.org/) & [Jupytext](https://jupytext.readthedocs.io/): Interactive notebooks paired with `py:percent` scripts.
- [Ruff](https://docs.astral.sh/ruff/), [ty](https://docs.astral.sh/ty/), [pytest](https://docs.pytest.org/), & [prek](https://prek.j178.dev/): Linting, formatting, type checking, headless figure tests, and Git hooks.
- [`kaggle_style`](./src/kaggle_style/): Shared warm-neutral light/dark Matplotlib theme, editorial figure chrome, and inline-styled HTML tables (`HtmlTable`).
- [Polars](https://pola.rs/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://github.com/catboost/catboost), [GPBoost](https://github.com/fabsig/GPBoost), [PyTabKit](https://github.com/dholzmueller/pytabkit), [TabICL](https://github.com/soda-inria/tabicl), [PyTorch](https://pytorch.org/), [Matplotlib](https://matplotlib.org/), and [seaborn](https://seaborn.pydata.org/).

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

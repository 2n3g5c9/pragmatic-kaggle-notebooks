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
    <a href="#-notebook-sync--quality-gates">Notebook sync &amp; quality gates</a>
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

- [Titanic: Machine Learning from Disaster](./titanic-machine-learning-from-disaster/notebook/titanic-a-pragmatic-approach.ipynb) ([Jupytext `.py`](./titanic-machine-learning-from-disaster/notebook/titanic-a-pragmatic-approach.py))

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)** (Astral's Python and project manager). `uv` provisions the pinned **Python 3.14** runtime (from [`.python-version`](./.python-version)) and all locked dependencies from [`uv.lock`](./uv.lock), with no manual Python or Conda setup required.

> **Note:** Python is pinned to `3.14` because `catboost` prebuilt binary wheels currently support up to CPython 3.14.

### Installation

Clone the repository, sync the environment, and install the [`prek`](https://prek.j178.dev/) Git hooks:

```bash
git clone https://github.com/2n3g5c9/kaggle-notebooks
cd kaggle-notebooks
uv sync --locked
uv run prek install
```

### How to use

Launch **JupyterLab** (recommended, preconfigured via [`.jupyter/`](./.jupyter) with the **Catppuccin Latte** theme, **`ty` & `ruff` LSP**, cell formatting on save, cell execution timings, live CPU/RAM usage, and interactive Matplotlib widgets) or **Jupyter Notebook** from the repository root:

```bash
just lab
# or without just:
JUPYTER_CONFIG_PATH=.jupyter uv run jupyter lab
```

To download Kaggle competition datasets automatically from inside a notebook, configure your Kaggle API credentials in `~/.kaggle/kaggle.json` (or `KAGGLE_API_TOKEN`).

## 🛠️ Notebook sync & quality gates

### Jupytext pairing (`py:percent`)

Every `.ipynb` notebook is paired with a lightweight `py:percent` `.py` companion via **[Jupytext](https://jupytext.readthedocs.io/)** (configured in [`pyproject.toml`](./pyproject.toml)). Edit the compact `.py` script in your editor or with AI agents (no megabytes of base64 outputs), or edit in JupyterLab (which syncs automatically on save), then synchronize and format paired files with:

```bash
uv run python scripts/jupytext_sync.py --sync
```

A `prek` pre-commit hook automatically runs `--pre-commit` whenever a `.py` or `.ipynb` file changes (syncing drifted pairs, verifying both files are staged in the Git index, and pausing the commit if updates need staging), while CI enforces a strict read-only parity check:

```bash
uv run python scripts/jupytext_sync.py --check
```

### Prek, Astral checks & security audit

This repository uses **[prek](https://prek.j178.dev/)** together with the full **[Astral](https://astral.sh/)** toolchain across Python scripts and Jupyter notebooks. A [`justfile`](./justfile) provides shortcuts for common tasks (`just` lists all recipes):

```bash
# Common just recipes
just setup       # Sync environment and install prek hooks
just lab         # Launch JupyterLab
just sync        # Sync paired .ipynb / .py files and format code cells
just check       # Run sync-check, ruff lint/format, ty, and uv audit
just hooks       # Run all prek hooks across tracked files

# Equivalent direct commands
uv run prek run --all-files
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv audit --locked --preview-features audit-command
```

## 🪄 Tech/frameworks used

- [Python 3.14](https://www.python.org/): Modern Python runtime managed automatically via `uv`.
- [JupyterLab 4](https://jupyter.org/), [Jupyter Notebook 7](https://jupyter.org/), & [Jupytext](https://jupytext.readthedocs.io/): Interactive notebooks paired with compact `py:percent` Python scripts.
- [uv](https://docs.astral.sh/uv/): Fast Python version manager, dependency resolver, universal lockfile (`uv.lock`), dependency cooldowns, and `uv audit`.
- [Ruff](https://docs.astral.sh/ruff/): Fast Python linter and code formatter with native `.ipynb` support.
- [ty](https://docs.astral.sh/ty/): Fast static type checker and language server with cross-cell `.ipynb` support.
- [prek](https://prek.j178.dev/): Rust-native Git hook manager enforcing repo hygiene, Jupytext sync parity, lockfile integrity, and Astral checks.
- [Polars](https://pola.rs/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://github.com/catboost/catboost), [statsmodels](https://www.statsmodels.org/), [Matplotlib](https://matplotlib.org/), and [seaborn](https://seaborn.pydata.org/).

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

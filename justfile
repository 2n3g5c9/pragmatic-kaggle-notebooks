set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load

# List available recipes
default:
    @just --list --unsorted

# Sync locked environment and install prek Git hooks
[group('setup')]
setup:
    uv sync --locked
    uv run prek install

# Upgrade locked dependencies (respecting tool.uv.exclude-newer cooldown)
[group('setup')]
upgrade:
    uv lock --upgrade
    uv sync

# Launch JupyterLab (with repo Catppuccin Latte theme and ty/Ruff LSP config)
[group('notebooks')]
lab:
    JUPYTER_CONFIG_PATH=.jupyter uv run jupyter lab

# Launch Jupyter Notebook (with repo Jupyter config)
[group('notebooks')]
notebook:
    JUPYTER_CONFIG_PATH=.jupyter uv run jupyter notebook

# Sync paired .ipynb and Jupytext .py files and format code cells
[group('notebooks')]
sync:
    uv run --locked python scripts/jupytext_sync.py --sync

# Verify paired .ipynb and Jupytext .py files are in sync (read-only)
[group('notebooks')]
sync-check:
    uv run --locked python scripts/jupytext_sync.py --check

# Pair a new .ipynb notebook with a py:percent Jupytext script
[group('notebooks')]
pair path:
    uv run --locked jupytext --set-formats ipynb,py:percent "{{ path }}"

# Execute a notebook headlessly in-place via nbconvert
[group('notebooks')]
execute path:
    uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 "{{ path }}"

# Lint Python code and notebooks with Ruff
[group('quality')]
lint:
    uv run --locked ruff check .

# Format code and notebooks with Ruff and sync Jupytext pairs
[group('quality')]
fmt:
    uv run --locked ruff format .
    uv run --locked python scripts/jupytext_sync.py --sync

# Check Ruff formatting without modifying files
[group('quality')]
fmt-check:
    uv run --locked ruff format --check .

# Run static type-checking across Python files and notebooks with ty
[group('quality')]
typecheck:
    uv run --locked ty check

# Audit locked dependencies for known vulnerabilities
[group('quality')]
audit:
    uv audit --locked --preview-features audit-command

# Run all prek hooks across tracked files
[group('quality')]
hooks:
    uv run --locked prek run --all-files

# Run the full local CI verification suite
[group('quality')]
check: sync-check lint fmt-check typecheck audit

# Remove local tool caches and generated scratch directories
[group('maintenance')]
clean:
    rm -rf .ruff_cache
    find . -path './.venv' -prune -o \( -name '.ipynb_checkpoints' -o -name '.virtual_documents' -o -name '__pycache__' -o -name 'catboost_info' \) -exec rm -rf {} +

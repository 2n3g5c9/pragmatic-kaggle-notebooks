"""Synchronize and verify parity between paired Jupyter notebooks (.ipynb) and Jupytext (.py)."""

from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
from pathlib import Path
from typing import Any

import jupytext

REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORED_DIRS = {
    ".git",
    ".ipynb_checkpoints",
    ".ruff_cache",
    ".venv",
    ".virtual_documents",
    "__pycache__",
    "catboost_info",
}


def _is_ignored(path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.parts)


def _is_jupytext_py(path: Path) -> bool:
    """Return True if a .py file starts with a Jupytext YAML header."""
    try:
        with path.open(encoding="utf-8") as fh:
            if fh.readline().strip() != "# ---":
                return False
            for _ in range(30):
                line = fh.readline()
                if not line:
                    return False
                stripped = line.strip()
                if stripped.startswith("#   jupytext:") or stripped == "# jupytext:":
                    return True
                if stripped == "# ---":
                    return False
    except OSError:
        return False
    return False


def discover_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Find all (.ipynb, .py) notebook pairs (including unpaired files) under root."""
    stems: dict[Path, tuple[Path, Path]] = {}

    for nb_path in sorted(root.rglob("*.ipynb")):
        if _is_ignored(nb_path):
            continue
        stems[nb_path.with_suffix("")] = (nb_path, nb_path.with_suffix(".py"))

    for py_path in sorted(root.rglob("*.py")):
        if _is_ignored(py_path):
            continue
        if _is_jupytext_py(py_path):
            stems.setdefault(py_path.with_suffix(""), (py_path.with_suffix(".ipynb"), py_path))

    return [stems[key] for key in sorted(stems)]


def _normalize_nb(nb: Any) -> list[tuple[str, str]]:
    return [(cell.cell_type, cell.source.rstrip("\n")) for cell in nb.cells]


def _normalize_cells(path: Path) -> list[tuple[str, str]]:
    return _normalize_nb(jupytext.read(path))


def _normalize_cells_text(text: str, fmt: str) -> list[tuple[str, str]]:
    return _normalize_nb(jupytext.reads(text, fmt=fmt))


def _diff_cells(
    nb_cells: list[tuple[str, str]],
    py_cells: list[tuple[str, str]],
    rel_nb: Path,
    rel_py: Path,
) -> list[str]:
    issues: list[str] = []
    if len(nb_cells) != len(py_cells):
        issues.append(
            f"Cell count mismatch between {rel_nb} ({len(nb_cells)} cells) "
            f"and {rel_py} ({len(py_cells)} cells)"
        )
        return issues

    for idx, ((nb_type, nb_src), (py_type, py_src)) in enumerate(
        zip(nb_cells, py_cells, strict=True)
    ):
        if nb_type != py_type:
            issues.append(
                f"{rel_nb} cell {idx}: type mismatch (.ipynb={nb_type!r} vs .py={py_type!r})"
            )
        elif nb_src != py_src:
            diff = "\n".join(
                difflib.unified_diff(
                    nb_src.splitlines(),
                    py_src.splitlines(),
                    fromfile=f"{rel_nb}:cell-{idx}",
                    tofile=f"{rel_py}:cell-{idx}",
                    lineterm="",
                )
            )
            issues.append(f"Cell {idx} content differs:\n{diff}")

    return issues


def check_pair(nb_path: Path, py_path: Path, root: Path = REPO_ROOT) -> list[str]:
    """Compare cell types and sources of a paired (.ipynb, .py) notebook."""
    rel_nb = nb_path.relative_to(root)
    rel_py = py_path.relative_to(root)

    if not nb_path.exists():
        return [f"Missing paired notebook: {rel_nb} (for {rel_py})"]
    if not py_path.exists():
        return [f"Missing paired Jupytext script: {rel_py} (for {rel_nb})"]

    return _diff_cells(_normalize_cells(nb_path), _normalize_cells(py_path), rel_nb, rel_py)


def _git_lines(root: Path, args: list[str]) -> set[Path] | None:
    res = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    return {Path(line.strip()) for line in res.stdout.splitlines() if line.strip()}


def _git_show_index(root: Path, rel_path: Path) -> str | None:
    res = subprocess.run(
        ["git", "show", f":{rel_path.as_posix()}"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if res.returncode != 0:
        return None
    return res.stdout


def _format_and_align(nb_path: Path, py_path: Path, root: Path = REPO_ROOT) -> bool:
    """Format .ipynb code cells with Ruff and refresh .py if cells changed."""
    changed = False
    fmt_check = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", str(nb_path)],
        capture_output=True,
        check=False,
    )
    if fmt_check.returncode != 0:
        subprocess.run([sys.executable, "-m", "ruff", "format", str(nb_path)], check=True)
        changed = True
    if check_pair(nb_path, py_path, root=root):
        subprocess.run(
            [sys.executable, "-m", "jupytext", "--to", "py:percent", str(nb_path)],
            check=True,
        )
        changed = True
    return changed


def _check_git_index(root: Path, pairs: list[tuple[Path, Path]]) -> int:
    """Verify that paired files are both tracked in the Git index and match in the index."""
    indexed = _git_lines(root, ["ls-files", "--cached"])
    if indexed is None:
        return 0

    to_stage: list[tuple[Path, Path]] = []
    messages: list[str] = []

    for nb_path, py_path in pairs:
        rel_nb = nb_path.relative_to(root)
        rel_py = py_path.relative_to(root)
        nb_in_idx = rel_nb in indexed
        py_in_idx = rel_py in indexed

        if nb_in_idx != py_in_idx:
            missing = rel_py if nb_in_idx else rel_nb
            messages.append(f"Companion file is not staged in the Git index: {missing}")
            to_stage.append((rel_nb, rel_py))
            continue

        if nb_in_idx and py_in_idx:
            nb_blob = _git_show_index(root, rel_nb)
            py_blob = _git_show_index(root, rel_py)
            if nb_blob is not None and py_blob is not None:
                idx_issues = _diff_cells(
                    _normalize_cells_text(nb_blob, "ipynb"),
                    _normalize_cells_text(py_blob, "py:percent"),
                    rel_nb,
                    rel_py,
                )
                if idx_issues:
                    messages.append(
                        f"Staged Git index contents are out of sync between {rel_nb} and {rel_py}."
                    )
                    messages.extend(idx_issues)
                    to_stage.append((rel_nb, rel_py))

    if messages:
        for msg in messages:
            print(msg, file=sys.stderr)
        paths = " ".join(f"{nb} {py}" for nb, py in to_stage)
        print(
            f"\nStage both paired files (`git add {paths}`) and re-run `git commit`.",
            file=sys.stderr,
        )
        return 1

    return 0


def sync_pairs(
    pairs: list[tuple[Path, Path]],
    *,
    pre_commit: bool = False,
    root: Path = REPO_ROOT,
) -> int:
    """Sync out-of-sync paired notebooks and keep .ipynb code cells Ruff-formatted."""
    staged = (
        (_git_lines(root, ["diff", "--cached", "--name-only"]) or set()) if pre_commit else set()
    )
    synced_pairs: list[tuple[Path, Path]] = []

    for nb_path, py_path in pairs:
        rel_nb = nb_path.relative_to(root)
        rel_py = py_path.relative_to(root)
        updated = False

        if not py_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jupytext",
                    "--set-formats",
                    "ipynb,py:percent",
                    str(nb_path),
                ],
                check=True,
            )
            updated = True
        elif not nb_path.exists():
            subprocess.run(
                [sys.executable, "-m", "jupytext", "--to", "ipynb", str(py_path)],
                check=True,
            )
            updated = True
        elif check_pair(nb_path, py_path, root=root):
            if pre_commit and rel_py in staged and rel_nb not in staged:
                # Trust the staged .py over an unstaged/stashed .ipynb regardless of mtime
                subprocess.run(
                    [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py_path)],
                    check=True,
                )
            elif pre_commit and rel_nb in staged and rel_py not in staged:
                # Trust the staged .ipynb over an unstaged/stashed .py regardless of mtime
                subprocess.run(
                    [sys.executable, "-m", "jupytext", "--to", "py:percent", str(nb_path)],
                    check=True,
                )
            else:
                subprocess.run(
                    [sys.executable, "-m", "jupytext", "--sync", str(nb_path)],
                    check=True,
                )
            updated = True

        if _format_and_align(nb_path, py_path, root=root):
            updated = True

        if updated:
            synced_pairs.append((rel_nb, rel_py))

    status = check_all(pairs, root=root)
    if status != 0:
        return status

    if synced_pairs:
        for rel_nb, rel_py in synced_pairs:
            print(f"Synchronized pair: {rel_nb} <-> {rel_py}")
        if pre_commit:
            to_stage = " ".join(f"{nb} {py}" for nb, py in synced_pairs)
            print(
                f"\nPaired notebooks were updated to stay in sync. "
                f"Stage both files (`git add {to_stage}`) and re-run `git commit`.",
                file=sys.stderr,
            )
            return 1

    if pre_commit:
        return _check_git_index(root, pairs)

    return 0


def check_all(pairs: list[tuple[Path, Path]], root: Path = REPO_ROOT) -> int:
    all_issues: list[str] = []
    for nb_path, py_path in pairs:
        all_issues.extend(check_pair(nb_path, py_path, root=root))

    if all_issues:
        for issue in all_issues:
            print(issue, file=sys.stderr)
        print(
            "\nNotebooks and Jupytext scripts are out of sync. "
            "Run `just sync` (or `uv run python scripts/jupytext_sync.py --sync`) "
            "to synchronize them.",
            file=sys.stderr,
        )
        return 1

    print(f"All {len(pairs)} paired notebook(s) are in sync.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify paired .ipynb and .py files have identical cells (default).",
    )
    mode.add_argument(
        "--sync",
        action="store_true",
        help="Synchronize paired .ipynb and .py files and format code cells.",
    )
    mode.add_argument(
        "--pre-commit",
        action="store_true",
        help="Git-index-aware pre-commit hook: syncs drifted pairs and blocks partial commits.",
    )
    args = parser.parse_args()

    pairs = discover_pairs(REPO_ROOT)
    if args.sync:
        return sync_pairs(pairs, pre_commit=False)
    if args.pre_commit:
        return sync_pairs(pairs, pre_commit=True)
    return check_all(pairs)


if __name__ == "__main__":
    raise SystemExit(main())

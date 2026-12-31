"""Package source code, tests, README, and optional model/results into a submission ZIP."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

INCLUDE_PATHS: tuple[str, ...] = (
    "src",
    "scripts",
    "tests",
    "pyproject.toml",
    "requirements.txt",
    "README.md",
    "data/.gitkeep",
)
RESULT_PATHS: tuple[str, ...] = (
    "outputs/ablation_results.csv",
    "outputs/ablation_results.md",
    "outputs/best_model_info.json",
    "outputs/class_distribution.csv",
    "outputs/history",
    "outputs/metrics",
    "outputs/plots",
)
EXCLUDE_PARTS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "data",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".coverage",
        "htmlcov",
        "captures",
        "recordings",
    }
)
EXCLUDE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".zip"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a clean ZIP archive of the FER2013 application source code."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fer_submission.zip"),
        help="Destination ZIP filename.",
    )
    parser.add_argument(
        "--include-weights",
        action="store_true",
        help="Include outputs/checkpoints/best_model.pt inside the archive if present.",
    )
    parser.add_argument(
        "--include-results",
        action="store_true",
        help="Include generated metrics, history, tables, and plots from outputs/.",
    )
    return parser.parse_args()


def _should_exclude(path: Path) -> bool:
    if any(part in EXCLUDE_PARTS or part.endswith(".egg-info") for part in path.parts):
        return True
    return path.suffix.lower() in EXCLUDE_SUFFIXES


def _add_path(zf: zipfile.ZipFile, project_root: Path, rel: str) -> int:
    target = project_root / rel
    if not target.exists():
        return 0
    if target.is_file():
        zf.write(target, arcname=Path(rel).as_posix())
        return 1

    added = 0
    for item in sorted(target.rglob("*")):
        if not item.is_file():
            continue
        rel_item = item.relative_to(project_root)
        if _should_exclude(rel_item):
            continue
        zf.write(item, arcname=rel_item.as_posix())
        added += 1
    return added


def build_submission_zip(
    project_root: Path,
    output_zip: Path,
    include_weights: bool = False,
    include_results: bool = False,
) -> tuple[Path, int]:
    """Create the submission ZIP and return ``(zip_path, file_count)``."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_PATHS:
            count += _add_path(zf, project_root, rel)

        if include_results:
            for rel in RESULT_PATHS:
                count += _add_path(zf, project_root, rel)

        if include_weights:
            ckpt = project_root / "outputs" / "checkpoints" / "best_model.pt"
            if ckpt.is_file():
                zf.write(ckpt, arcname="outputs/checkpoints/best_model.pt")
                count += 1
            else:
                print(f"Warning: '{ckpt}' not found; skipping weights.")

    if count == 0:
        raise RuntimeError(f"No files were packaged from '{project_root}'.")
    return output_zip, count


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    zip_path, count = build_submission_zip(
        project_root=project_root,
        output_zip=args.output,
        include_weights=args.include_weights,
        include_results=args.include_results,
    )
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Created {zip_path} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

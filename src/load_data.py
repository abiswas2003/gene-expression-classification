"""
Load cancer classification data for the pipeline.

Primary dataset: Golub leukemia gene expression (ALL vs AML) from
data/raw/golub_leukemia/. Fallback: sklearn Wisconsin breast cancer
(built-in demo) when Golub files are missing.

See data/README.md for Golub download instructions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.datasets import load_breast_cancer

# Project root is one level up from this file (bio_project/src/load_data.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "golub_leukemia"

# Broad Institute GenePattern file names.
TRAIN_EXPRESSION = "ALL_AML_train.data.txt"
TRAIN_LABELS = "ALL_AML_train.labels.txt"
TEST_EXPRESSION = "ALL_AML_independent.data.txt"
TEST_LABELS = "ALL_AML_independent.labels.txt"

REQUIRED_GOLUB_FILES = [
    TRAIN_EXPRESSION,
    TRAIN_LABELS,
    TEST_EXPRESSION,
    TEST_LABELS,
]

GOLUB_SOURCE = "golub_leukemia (Broad Institute GenePattern)"
FALLBACK_SOURCE = "sklearn.datasets.load_breast_cancer (built-in fallback demo dataset)"

VALID_GOLUB_LABELS = {"ALL", "AML"}


def _resolve_data_dir(data_dir: Path | str | None) -> Path:
    """Return the directory containing raw Golub files."""
    return Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR


def list_missing_golub_files(
    data_dir: Path | str | None = None,
    split: Literal["train", "test", "all"] = "all",
) -> list[Path]:
    """Return paths of Golub files that are missing for the requested split."""
    data_dir = _resolve_data_dir(data_dir)
    required: list[str] = []
    if split in ("train", "all"):
        required.extend([TRAIN_EXPRESSION, TRAIN_LABELS])
    if split in ("test", "all"):
        required.extend([TEST_EXPRESSION, TEST_LABELS])
    return [data_dir / name for name in required if not (data_dir / name).is_file()]


def golub_files_available(
    data_dir: Path | str | None = None,
    split: Literal["train", "test", "all"] = "all",
) -> bool:
    """Return True if the Golub files needed for the requested split are present."""
    return len(list_missing_golub_files(data_dir=data_dir, split=split)) == 0


# Keep private alias used by older call sites / tests.
def _golub_files_available(data_dir: Path, split: Literal["train", "test", "all"]) -> bool:
    return golub_files_available(data_dir=data_dir, split=split)


def _require_file(path: Path) -> None:
    """Raise a clear error if a required raw file is missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Golub data file: {path}\n\n"
            "Expected layout:\n"
            f"  {DEFAULT_DATA_DIR}/\n"
            f"    {TRAIN_EXPRESSION}\n"
            f"    {TRAIN_LABELS}\n"
            f"    {TEST_EXPRESSION}\n"
            f"    {TEST_LABELS}\n\n"
            "Download instructions: data/README.md\n"
            "Or run: python -m src.load_data --check"
        )


def load_expression_matrix(path: Path | str) -> pd.DataFrame:
    """
    Load a Golub *.data.txt expression file.

    Returns a DataFrame of shape (n_samples, n_genes):
    - index: sample IDs
    - columns: gene accession numbers
    - values: expression measurements
    """
    path = Path(path)
    _require_file(path)

    try:
        with path.open("r", encoding="utf-8") as handle:
            # First line: gene count and sample count (informational).
            dims_line = handle.readline().strip()
            header = handle.readline().rstrip("\n").split("\t")
    except OSError as exc:
        raise OSError(f"Could not read expression file {path}: {exc}") from exc

    if len(header) < 3:
        raise ValueError(
            f"Expression file looks incorrectly formatted: {path}\n"
            "Expected header columns: 'Gene Description', 'Gene Accession Number', "
            "then one column per sample.\n"
            f"Got {len(header)} column(s). See data/README.md for the file format."
        )

    gene_id_col = "Gene Accession Number"
    if gene_id_col not in header:
        raise ValueError(
            f"Expression file is missing the '{gene_id_col}' column: {path}\n"
            f"Header starts with: {header[:5]}\n"
            "Make sure you downloaded the GenePattern ALL/AML *.data.txt files."
        )

    # Columns 0–1 are gene metadata; remaining columns are sample IDs.
    sample_ids = header[2:]
    if not sample_ids:
        raise ValueError(
            f"No sample columns found in expression file: {path}\n"
            "The file may be truncated or the wrong download."
        )

    try:
        # Line 1 is gene/sample counts; line 2 is the real header.
        # skiprows=1 keeps the header for pandas (do NOT skip both lines).
        df = pd.read_csv(
            path,
            sep="\t",
            skiprows=1,
            usecols=[gene_id_col, *sample_ids],
            index_col=gene_id_col,
        )
    except Exception as exc:
        raise ValueError(
            f"Failed to parse expression values from {path}.\n"
            f"Parser error: {exc}\n"
            "Check that the file is tab-separated GenePattern ALL/AML data."
        ) from exc

    if df.empty:
        raise ValueError(f"Expression file has no gene rows: {path}")

    # Transpose so each row is one sample (samples x genes — standard ML layout).
    expression = df.T
    expression.index = expression.index.astype(str)
    expression.index.name = "sample_id"
    expression.columns.name = "gene_id"

    # Coerce to numeric; non-numeric cells become NaN and are reported.
    expression = expression.apply(pd.to_numeric, errors="coerce")
    if expression.isna().any().any():
        n_missing = int(expression.isna().sum().sum())
        # Common failure mode: Affymetrix call letters (A/P/M) left in the matrix.
        raise ValueError(
            f"Expression file contains {n_missing} non-numeric value(s): {path}\n"
            "This usually means the file still has Affymetrix 'call' columns "
            "(A/P/M) misaligned into the expression matrix.\n"
            "Fix by regenerating Golub files:\n"
            "  python -m src.download_golub\n"
            "Then restart Streamlit / clear cache (menu → Clear cache)."
        )

    return expression


def load_labels(path: Path | str) -> pd.Series:
    """
    Load a Golub *.labels.txt file.

    Returns a Series indexed by sample_id with string labels ('ALL' or 'AML').
    """
    path = Path(path)
    _require_file(path)

    try:
        labels = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["sample_id", "label"],
            dtype={"sample_id": str, "label": str},
        )
    except Exception as exc:
        raise ValueError(
            f"Failed to parse label file {path}.\n"
            "Expected two tab-separated columns per line: sample_id and ALL/AML.\n"
            f"Parser error: {exc}"
        ) from exc

    if labels.empty or labels.shape[1] < 2:
        raise ValueError(
            f"Label file is empty or missing columns: {path}\n"
            "Expected format: sample_id<TAB>ALL  or  sample_id<TAB>AML"
        )

    labels["sample_id"] = labels["sample_id"].astype(str).str.strip()
    labels["label"] = labels["label"].str.strip().str.upper()

    invalid = sorted(set(labels["label"]) - VALID_GOLUB_LABELS)
    if invalid:
        raise ValueError(
            f"Label file contains unexpected class values: {invalid}\n"
            f"File: {path}\n"
            f"Expected only: {sorted(VALID_GOLUB_LABELS)}"
        )

    if labels["sample_id"].duplicated().any():
        dupes = labels.loc[labels["sample_id"].duplicated(), "sample_id"].tolist()[:5]
        raise ValueError(
            f"Duplicate sample IDs in label file {path}: {dupes}"
        )

    return labels.set_index("sample_id")["label"]


def load_golub_leukemia(
    data_dir: Path | str | None = None,
    split: Literal["train", "test", "all"] = "all",
) -> dict[str, Any]:
    """
    Load Golub leukemia expression data and class labels.

    Requires raw files under data/raw/golub_leukemia/. Use load_data() for
    automatic fallback when files are missing.

    Parameters
    ----------
    data_dir : path-like, optional
        Directory with the four ALL_AML_* files. Defaults to data/raw/golub_leukemia/.
    split : {'train', 'test', 'all'}
        Which split to return. 'all' concatenates train and independent test sets.

    Returns
    -------
    dict with keys:
        X, y, feature_names, target_names, sample_ids, source
        plus gene_ids and split (Golub-only extras)
    """
    data_dir = _resolve_data_dir(data_dir)

    missing = list_missing_golub_files(data_dir=data_dir, split=split)
    if missing:
        missing_names = "\n".join(f"  - {p.name}" for p in missing)
        raise FileNotFoundError(
            f"Golub ALL/AML files are missing from: {data_dir}\n\n"
            f"Missing:\n{missing_names}\n\n"
            "Download all four files into that folder — see data/README.md.\n"
            "Or run: python -m src.load_data --check"
        )

    splits_to_load: list[tuple[str, Path, Path]] = []
    if split in ("train", "all"):
        splits_to_load.append(
            ("train", data_dir / TRAIN_EXPRESSION, data_dir / TRAIN_LABELS)
        )
    if split in ("test", "all"):
        splits_to_load.append(
            ("test", data_dir / TEST_EXPRESSION, data_dir / TEST_LABELS)
        )

    expression_frames: list[pd.DataFrame] = []
    label_series: list[pd.Series] = []
    split_labels: list[str] = []

    for split_name, expr_path, label_path in splits_to_load:
        X_part = load_expression_matrix(expr_path)
        y_part = load_labels(label_path)

        # Keep only samples that appear in both files.
        common = X_part.index.intersection(y_part.index)
        if len(common) == 0:
            raise ValueError(
                f"No overlapping sample IDs between:\n"
                f"  expression: {expr_path.name}\n"
                f"  labels:     {label_path.name}\n"
                "Sample IDs must match exactly (as strings)."
            )
        if len(common) != len(X_part) or len(common) != len(y_part):
            missing_in_labels = sorted(set(X_part.index) - set(y_part.index))
            missing_in_expr = sorted(set(y_part.index) - set(X_part.index))
            raise ValueError(
                "Sample IDs in expression and label files do not match.\n"
                f"  Files: {expr_path.name} / {label_path.name}\n"
                f"  Missing labels for: {missing_in_labels[:5]}\n"
                f"  Missing expression for: {missing_in_expr[:5]}"
            )

        expression_frames.append(X_part.loc[common])
        label_series.append(y_part.loc[common])
        split_labels.extend([split_name] * len(common))

    X = pd.concat(expression_frames, axis=0)
    y = pd.concat(label_series, axis=0)

    # Align gene columns across train/test if both were loaded.
    if X.columns.duplicated().any():
        raise ValueError(
            "Duplicate gene IDs found in the expression matrix. "
            "Check that accession numbers are unique."
        )

    # Confirm ML layout: samples x genes.
    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(
            f"Unexpected Golub matrix shape {X.shape}. "
            "Expected samples x genes (e.g. ~72 x ~7129)."
        )

    feature_names = X.columns.astype(str).tolist()
    target_names = sorted(y.unique().tolist())
    if set(target_names) != VALID_GOLUB_LABELS:
        raise ValueError(
            f"Unexpected Golub labels {target_names}; expected {sorted(VALID_GOLUB_LABELS)}."
        )

    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "target_names": target_names,
        "sample_ids": X.index.astype(str).tolist(),
        "source": GOLUB_SOURCE,
        "gene_ids": feature_names,
        "split": pd.Series(split_labels, index=X.index, name="split"),
    }


def load_breast_cancer_fallback() -> dict[str, Any]:
    """
    Load sklearn's Wisconsin breast cancer dataset (no download required).

    Built-in fallback used when Golub files are not present. Features are
    cytology measurements, not gene expression — Golub is preferred for
    bioinformatics alignment (see data/README.md).
    """
    bunch = load_breast_cancer()
    target_map = dict(enumerate(bunch.target_names))

    X = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    X.index = [f"sample_{i}" for i in range(len(X))]
    X.index.name = "sample_id"

    y = pd.Series(
        [target_map[label] for label in bunch.target],
        index=X.index,
        name="label",
    )

    return {
        "X": X,
        "y": y,
        "feature_names": list(bunch.feature_names),
        "target_names": list(bunch.target_names),
        "sample_ids": X.index.tolist(),
        "source": FALLBACK_SOURCE,
        "gene_ids": None,
        "split": None,
    }


def load_data(
    data_dir: Path | str | None = None,
    split: Literal["train", "test", "all"] = "all",
) -> dict[str, Any]:
    """
    Load project data: Golub leukemia if raw files exist, else breast cancer fallback.

    Parameters
    ----------
    data_dir : path-like, optional
        Directory for Golub raw files. Defaults to data/raw/golub_leukemia/.
    split : {'train', 'test', 'all'}
        Golub split to load (ignored when using the fallback dataset).

    Returns
    -------
    dict with keys:
        X              — DataFrame (n_samples, n_features / genes)
        y              — Series of class labels
        feature_names  — list of feature/gene names
        target_names   — list of class names
        sample_ids     — list of sample identifiers
        source         — string describing which dataset was loaded
        plus optional gene_ids / split for Golub
    """
    data_dir = _resolve_data_dir(data_dir)
    if golub_files_available(data_dir=data_dir, split=split):
        return load_golub_leukemia(data_dir=data_dir, split=split)
    return load_breast_cancer_fallback()


def check_golub_status(data_dir: Path | str | None = None) -> int:
    """
    Print whether Golub files are present and return an exit code.

    Returns
    -------
    0 if all four Golub files exist, 1 otherwise.
    """
    data_dir = _resolve_data_dir(data_dir)
    print("Golub ALL/AML dataset check")
    print(f"  Expected directory: {data_dir}")
    print()

    if not data_dir.exists():
        print(f"  Directory does not exist yet.")
        print("  Create it with: mkdir -p data/raw/golub_leukemia")
        print()
        for name in REQUIRED_GOLUB_FILES:
            print(f"  [MISSING] {name}")
        print()
        print("Status: Golub files not found — pipeline will use sklearn breast cancer fallback.")
        print("Download instructions: data/README.md")
        return 1

    all_present = True
    for name in REQUIRED_GOLUB_FILES:
        path = data_dir / name
        if path.is_file():
            size_kb = path.stat().st_size / 1024
            print(f"  [OK]      {name}  ({size_kb:.1f} KB)")
        else:
            print(f"  [MISSING] {name}")
            all_present = False

    print()
    if all_present:
        print("Status: Golub files found — load_data() will use gene-expression data (primary).")
        return 0

    print("Status: Golub files incomplete — pipeline will use sklearn breast cancer fallback.")
    print("Download the missing files into data/raw/golub_leukemia/ — see data/README.md")
    return 1


def print_dataset_summary(data: dict[str, Any]) -> None:
    """Print a short summary for quick sanity checks."""
    X = data["X"]
    y = data["y"]
    feature_names = data["feature_names"]

    print(f"Dataset source: {data['source']}")
    print(f"X shape: {X.shape}  (samples x features/genes)")
    print(f"y shape: {y.shape}")
    print("Class balance:")
    for label, count in y.value_counts().sort_index().items():
        print(f"  {label}: {count}")
    print("First 10 feature names:")
    for name in feature_names[:10]:
        print(f"  {name}")

    sample_ids = data.get("sample_ids")
    if sample_ids:
        print(f"Sample IDs: {len(sample_ids)} (e.g. {sample_ids[:3]})")

    split = data.get("split")
    if split is not None:
        print("Split counts:")
        for name, count in split.value_counts().sort_index().items():
            print(f"  {name}: {count}")


def main(argv: list[str] | None = None) -> int:
    """CLI: load data, or check Golub file presence."""
    parser = argparse.ArgumentParser(
        description="Load project data (Golub primary, sklearn fallback) or check Golub files."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether Golub ALL/AML files exist under data/raw/golub_leukemia/",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional override for the Golub raw data directory",
    )
    args = parser.parse_args(argv)

    if args.check:
        return check_golub_status(data_dir=args.data_dir)

    data = load_data(data_dir=args.data_dir)
    print_dataset_summary(data)

    if data["source"] == FALLBACK_SOURCE:
        print()
        print(
            "Note: using sklearn breast cancer fallback (not gene expression). "
            "Download Golub files to switch — see data/README.md "
            "or run: python -m src.load_data --check"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

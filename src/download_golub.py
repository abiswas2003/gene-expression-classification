"""
Download Golub ALL/AML gene-expression data and convert it into the format
expected by src/load_data.py.

Primary download host (GenePattern) is often unreachable. This script uses a
public KDnuggets mirror of the original Golub files, then writes:

  data/raw/golub_leukemia/
    ALL_AML_train.data.txt
    ALL_AML_train.labels.txt
    ALL_AML_independent.data.txt
    ALL_AML_independent.labels.txt
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "raw" / "golub_leukemia"

# Working public mirror of the original Golub leukemia files.
KDNUGETS_ZIP_URL = (
    "https://www.kdnuggets.com/data_mining_course/data/ALL_AML_original_data.zip"
)

# Optional GenePattern URLs (try first; fall back to KDnuggets on failure).
GENEPATTERN_FILES = {
    "ALL_AML_train.data.txt": (
        "https://datasets.genepattern.org/data/all_aml/ALL_AML_train.data.txt"
    ),
    "ALL_AML_train.labels.txt": (
        "https://datasets.genepattern.org/data/all_aml/ALL_AML_train.labels.txt"
    ),
    "ALL_AML_independent.data.txt": (
        "https://datasets.genepattern.org/data/all_aml/ALL_AML_independent.data.txt"
    ),
    "ALL_AML_independent.labels.txt": (
        "https://datasets.genepattern.org/data/all_aml/ALL_AML_independent.labels.txt"
    ),
}


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    """Download a URL and return raw bytes."""
    with urlopen(url, timeout=timeout) as response:
        return response.read()


def try_genepattern_download(out_dir: Path) -> bool:
    """Attempt GenePattern downloads. Return True if all four files succeed."""
    print("Trying GenePattern URLs…")
    try:
        for name, url in GENEPATTERN_FILES.items():
            print(f"  {name}")
            data = _download_bytes(url, timeout=20)
            (out_dir / name).write_bytes(data)
        print("GenePattern download succeeded.")
        return True
    except (URLError, OSError, TimeoutError) as exc:
        print(f"GenePattern unavailable ({exc}). Falling back to KDnuggets mirror.")
        return False


def _parse_sample_labels(text: str) -> dict[str, str]:
    """
    Parse table_ALL_AML_samples.txt into {sample_id: ALL|AML}.

    Lines look like:  1\\t\\tALL\\t\\tBM\\t...
    """
    labels: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)\s+(ALL|AML)\b", line, flags=re.IGNORECASE)
        if match:
            sample_id, label = match.group(1), match.group(2).upper()
            labels[sample_id] = label
    if len(labels) < 70:
        raise ValueError(
            f"Expected ~72 sample labels from table_ALL_AML_samples.txt, found {len(labels)}."
        )
    return labels


def _convert_expression_matrix(raw_path: Path, out_path: Path) -> list[str]:
    """
    Convert KDnuggets expression file (with Affymetrix 'call' columns) into
    GenePattern-style samples-as-columns format used by load_data.py.

    Important: raw rows often have one more field than the header, so pandas
    column alignment is unreliable. We parse by position instead:
      col0 = gene description, col1 = accession,
      cols 2,4,6,... = expression; cols 3,5,7,... = Affymetrix calls (dropped).
    """
    lines = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"Expression file is empty or truncated: {raw_path.name}")

    header_parts = lines[0].split("\t")
    if len(header_parts) < 4:
        raise ValueError(f"Unexpected header in {raw_path.name}: {header_parts[:5]}")

    # Header pattern: Gene Description | Gene Accession | sample | call | sample | call | ...
    sample_ids: list[str] = []
    for i in range(2, len(header_parts), 2):
        token = header_parts[i].strip()
        if re.fullmatch(r"\d+", token):
            sample_ids.append(token)

    if not sample_ids:
        raise ValueError(f"No sample IDs found in header of {raw_path.name}")

    n_samples = len(sample_ids)
    rows_out: list[list[str]] = []

    for line_no, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split("\t")
        # Need description, accession, then (value, call) pairs for each sample.
        needed = 2 + 2 * n_samples
        if len(parts) < needed - 1:
            # Some rows may omit a trailing empty field; require at least values.
            if len(parts) < 2 + n_samples:
                raise ValueError(
                    f"Row {line_no} in {raw_path.name} has {len(parts)} fields; "
                    f"expected about {needed}."
                )

        description = parts[0].strip()
        accession = parts[1].strip()
        values: list[str] = []
        for s in range(n_samples):
            value_idx = 2 + 2 * s
            if value_idx >= len(parts):
                raise ValueError(
                    f"Row {line_no} missing expression for sample {sample_ids[s]} "
                    f"in {raw_path.name}"
                )
            values.append(parts[value_idx].strip())

        # Sanity: expression values should be numeric (calls like A/P/M are skipped).
        for v in values[:3]:
            float(v)  # raises if misaligned onto call letters

        rows_out.append([description, accession, *values])

    n_genes = len(rows_out)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"{n_genes}\t{n_samples}\n")
        handle.write(
            "Gene Description\tGene Accession Number\t" + "\t".join(sample_ids) + "\n"
        )
        for row in rows_out:
            handle.write("\t".join(row) + "\n")

    return sample_ids


def _write_labels(sample_ids: list[str], label_map: dict[str, str], out_path: Path) -> None:
    """Write sample_id\\tALL/AML label file."""
    missing = [s for s in sample_ids if s not in label_map]
    if missing:
        raise ValueError(f"No labels for sample IDs: {missing[:10]}")
    with out_path.open("w", encoding="utf-8") as handle:
        for sample_id in sample_ids:
            handle.write(f"{sample_id}\t{label_map[sample_id]}\n")


def download_from_kdnuggets(out_dir: Path) -> None:
    """Download KDnuggets zip and convert into GenePattern-compatible files."""
    print(f"Downloading: {KDNUGETS_ZIP_URL}")
    zip_bytes = _download_bytes(KDNUGETS_ZIP_URL, timeout=120)
    print(f"Downloaded {len(zip_bytes) / 1024:.1f} KB zip archive.")

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        required = {
            "data_set_ALL_AML_train.txt",
            "data_set_ALL_AML_independent.txt",
            "table_ALL_AML_samples.txt",
        }
        if not required.issubset(set(names)):
            raise FileNotFoundError(
                f"Zip is missing expected files. Found: {names}"
            )

        tmp_dir = out_dir / "_download_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        zf.extractall(tmp_dir)

        train_raw = tmp_dir / "data_set_ALL_AML_train.txt"
        test_raw = tmp_dir / "data_set_ALL_AML_independent.txt"
        samples_raw = tmp_dir / "table_ALL_AML_samples.txt"

        label_map = _parse_sample_labels(samples_raw.read_text(encoding="utf-8", errors="replace"))
        print(f"Parsed {len(label_map)} sample labels (ALL/AML).")

        train_samples = _convert_expression_matrix(
            train_raw, out_dir / "ALL_AML_train.data.txt"
        )
        test_samples = _convert_expression_matrix(
            test_raw, out_dir / "ALL_AML_independent.data.txt"
        )
        _write_labels(train_samples, label_map, out_dir / "ALL_AML_train.labels.txt")
        _write_labels(test_samples, label_map, out_dir / "ALL_AML_independent.labels.txt")

        # Clean temporary extracted files.
        for path in tmp_dir.iterdir():
            path.unlink()
        tmp_dir.rmdir()

    print("Wrote GenePattern-compatible files to:")
    for name in (
        "ALL_AML_train.data.txt",
        "ALL_AML_train.labels.txt",
        "ALL_AML_independent.data.txt",
        "ALL_AML_independent.labels.txt",
    ):
        path = out_dir / name
        print(f"  [OK] {path.name}  ({path.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if try_genepattern_download(out_dir):
        return 0

    try:
        download_from_kdnuggets(out_dir)
    except Exception as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print(
            "See data/README.md for manual options. "
            "Until Golub files are present, the pipeline uses sklearn breast cancer fallback.",
            file=sys.stderr,
        )
        return 1

    print("\nNext steps:")
    print("  python -m src.load_data --check")
    print("  python -m src.load_data")
    print("  python -m src.evaluate")
    return 0


if __name__ == "__main__":
    sys.exit(main())

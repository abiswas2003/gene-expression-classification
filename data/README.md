# Data

## Primary vs fallback dataset

| Role | Dataset | Download needed? |
|------|---------|------------------|
| **Primary** | Golub leukemia gene expression (ALL vs AML) | Yes — see below |
| **Fallback** | `sklearn.datasets.load_breast_cancer` | No — bundled with scikit-learn |

**Primary (preferred):** **Golub ALL/AML leukemia** gene-expression microarray data
(~72 samples, ~7,129 genes). This is the bioinformatics-aligned dataset for this
portfolio project: real high-dimensional expression profiles with ALL vs AML labels.

**Fallback (backup):** If Golub files are not in `data/raw/golub_leukemia/`, the
pipeline automatically uses **`sklearn.datasets.load_breast_cancer`**. That dataset
is *not* gene expression (tumor cytology measurements). It keeps the app and
training scripts runnable before you download Golub. Once the four Golub files
are present, `load_data()` switches to gene expression automatically — no code
changes required.

## Dataset options considered

| Dataset | Task | Size | Why consider it |
|---------|------|------|-----------------|
| **Golub leukemia (chosen)** | ALL vs AML (binary) | ~72 samples, ~7,129 genes | Smallest, classic benchmark, simple labels, direct file download |
| Singh prostate | Tumor vs normal prostate | ~102 samples, ~12,600 genes | Still binary and easy to explain, slightly larger download |
| Ramaswamy multi-cancer (GCM) | 14 tumor types + normal | ~190 samples, ~16,000 genes | Good for multiclass subtypes, but more labels and biology to explain |

**We chose Golub leukemia** because it is the fastest to download, preprocess, and explain in a two-week portfolio: two clear classes, no clinical metadata parsing, and a tab-separated format that loads cleanly with pandas.

### Citation

Golub, T. R. et al. (1999). *Molecular classification of cancer: class discovery and class prediction by gene expression monitoring.* Science, 286(5439), 531–537.

Source: [Broad Institute GenePattern — ALL/AML](https://datasets.genepattern.org/data/all_aml/)

---

## Download instructions (Golub ALL/AML)

GenePattern (`datasets.genepattern.org`) is often unreachable (DNS / host down).
Prefer the automated downloader below — it tries GenePattern first, then a
working public KDnuggets mirror, and converts files into the format this repo expects.

### Recommended: automated download

From the **project root** (venv activated):

```bash
python -m src.download_golub
python -m src.load_data --check
python -m src.load_data
```

### Manual option A — GenePattern (if the host resolves)

```bash
mkdir -p data/raw/golub_leukemia
cd data/raw/golub_leukemia

curl -L -O https://datasets.genepattern.org/data/all_aml/ALL_AML_train.data.txt
curl -L -O https://datasets.genepattern.org/data/all_aml/ALL_AML_train.labels.txt
curl -L -O https://datasets.genepattern.org/data/all_aml/ALL_AML_independent.data.txt
curl -L -O https://datasets.genepattern.org/data/all_aml/ALL_AML_independent.labels.txt
```

If you see `curl: (6) Could not resolve host`, use the automated script instead.

### Manual option B — KDnuggets zip + converter

```bash
python -m src.download_golub
```

This downloads:
`https://www.kdnuggets.com/data_mining_course/data/ALL_AML_original_data.zip`
and writes the four files into `data/raw/golub_leukemia/`.

### Confirm the layout

```
data/
├── README.md
└── raw/
    └── golub_leukemia/
        ├── ALL_AML_train.data.txt
        ├── ALL_AML_train.labels.txt
        ├── ALL_AML_independent.data.txt
        └── ALL_AML_independent.labels.txt
```

### Check that files were found

From the project root:

```bash
python -m src.load_data --check
```

You should see `[OK]` for all four files. Then load the data:

```bash
python -m src.load_data
```

Expected summary: source = Golub, ~72 samples, ~7,129 genes, classes ALL / AML.

Then retrain / evaluate on gene expression:

```bash
python -m src.evaluate
```

---

### File format (brief)

**Expression files** (`*.data.txt`):

- Line 1: two integers — number of genes, number of samples
- Line 2: column headers — `Gene Description`, `Gene Accession Number`, then sample IDs
- Remaining lines: one gene per row; first two columns are metadata, remaining columns are expression values
- The loader **transposes** to **samples × genes** for machine learning

**Label files** (`*.labels.txt`):

- One sample per line: `sample_id<TAB>ALL` or `sample_id<TAB>AML`

The training split has 38 samples; the independent (test) split has 34 samples.
`load_data()` combines them by default (`split="all"`).

---

## Loading data in Python

From the project root:

```bash
# Check Golub files
python -m src.load_data --check

# Load primary (Golub) or fallback (sklearn) automatically
python -m src.load_data
```

Or import in a notebook / script:

```python
from src.load_data import load_data

data = load_data()
X, y = data["X"], data["y"]          # X: samples × genes/features
feature_names = data["feature_names"]
target_names = data["target_names"]
sample_ids = data["sample_ids"]
source = data["source"]              # tells you Golub vs fallback
```

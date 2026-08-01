# Gene Expression Classification Pipeline for Cancer Classification

A reproducible Python pipeline that classifies cancer from public gene expression microarray data. Built as a two-week portfolio project for graduate applications in computational science and engineering.

## What this project does

1. **Load** public Golub leukemia data (acute lymphoblastic leukemia vs acute myeloid leukemia)
2. **Preprocess** high-dimensional gene expression matrices (filtering, scaling, train/test splits)
3. **Train** classical machine learning classifiers (logistic regression, random forest, SVM)
4. **Evaluate** models with cross-validation, confusion matrices, and ROC curves
5. **Visualize** sample structure with PCA
6. **Interpret** which genes contribute most to predictions

## Dataset

**Primary (when downloaded):** **Golub ALL/AML leukemia** gene expression
(~72 samples, ~7,129 genes). This is real microarray data and is better aligned
with bioinformatics / computational biology than the fallback.

**Fallback (backup):** If Golub files are not present under
`data/raw/golub_leukemia/`, `load_data()` automatically uses
**`sklearn.datasets.load_breast_cancer`** so the pipeline still runs. That
fallback uses cytology measurements, **not** gene expression.

| Situation | What `load_data()` returns |
|-----------|----------------------------|
| Four Golub files in `data/raw/golub_leukemia/` | Gene expression, labels ALL / AML |
| Files missing or incomplete | sklearn breast cancer fallback |

Check status and download steps: [data/README.md](data/README.md)

```bash
python -m src.download_golub      # download Golub (uses working mirror if GenePattern fails)
python -m src.load_data --check   # are Golub files present?
python -m src.load_data           # load primary or fallback + print summary
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: register this venv as a Jupyter kernel (for notebooks in Cursor/VS Code)
python -m ipykernel install --user --name=bio_project --display-name="Python (bio_project)"
```

**Important:** Always activate `.venv` before running scripts or notebooks. If `jupyter` fails with `ModuleNotFoundError`, you are likely using a global Python install instead of the venv — use `python -m jupyter` (see below).

## Quick start (Phase 1 — data loading)

Runs with Golub if downloaded, otherwise sklearn breast cancer fallback:

```bash
python -m src.load_data --check
python -m src.load_data
```

To use the primary gene-expression dataset:

```bash
python -m src.download_golub
python -m src.load_data --check
python -m src.load_data
python -m src.evaluate
```

(`datasets.genepattern.org` often fails DNS — `download_golub` falls back to a
working KDnuggets mirror automatically. See [data/README.md](data/README.md).)

## Quick start (Phase 2 — preprocessing & EDA)

```bash
python src/preprocess.py
python -m jupyter nbconvert --to notebook --execute notebooks/exploratory_analysis.ipynb --inplace
ls results/pca_plot.png
```

To open the notebook interactively in Jupyter:

```bash
python -m jupyter notebook notebooks/exploratory_analysis.ipynb
```

In **Cursor/VS Code**, open the notebook and choose the kernel via the kernel picker in the top-right: **Python (bio_project)** or **`.venv/bin/python`**. That is a UI action — do not type it in the terminal.

## Quick start (Phase 3 — model training & evaluation)

From the project root with your virtual environment activated:

```bash
# Train models only (prints summary)
python -m src.train_models

# Train, evaluate, interpret, and save all result files (recommended)
python -m src.evaluate

# Or run interpretation alone after models are trained
python -m src.interpret
```

This creates:

```
results/
├── model_metrics.csv
├── logistic_confusion_matrix.png
├── random_forest_confusion_matrix.png
├── roc_curve.png
├── logistic_feature_importance.csv
├── random_forest_feature_importance.csv
├── logistic_feature_importance.png
└── random_forest_feature_importance.png
```

Verify the files:

```bash
ls results/
cat results/model_metrics.csv
```

View results in the dashboard:

```bash
streamlit run app.py
```

Then open **Model Results** in the sidebar.

## Quick start (Phase 3A — interactive dashboard)

From the project root with your virtual environment activated:

```bash
streamlit run app.py
```

This opens the **Cancer Data Explorer** multipage app in your browser. Navigation
groups pages under **About**, **Analysis**, **Results**, and **Reference**:

- Home, Project Summary, Research Background, Terminology
- Data Explorer, Visualizations
- Model Results, Interpretation (feature / gene rankings)
- Sources & Limitations

The app uses the same `load_data.py` and `preprocess.py` functions as the rest
of the pipeline. Run `python -m src.evaluate` first to populate **Model Results**.

## Project structure

```
bio_project/
├── app.py             # Streamlit entry point (st.navigation multipage app)
├── views/             # Streamlit multipage views (home, data explorer, …)
├── data/              # Raw data (downloaded locally) and data docs
├── notebooks/         # Exploratory Jupyter notebooks
├── src/               # Pipeline modules
│   ├── load_data.py   # Load Golub expression + labels
│   ├── preprocess.py  # Feature filtering and scaling
│   ├── dashboard_utils.py  # Streamlit chart helpers
│   ├── train_models.py
│   ├── evaluate.py
│   └── interpret.py
├── results/           # Figures and saved model outputs
└── report/            # Written project summary
```

## Stack

Python, pandas, NumPy, scikit-learn, matplotlib, SciPy, Jupyter, Streamlit, Plotly

## Status

- [x] Phase 1: Dataset selection and data loader
- [x] Phase 2: Preprocessing and EDA
- [x] Phase 3A: Interactive Streamlit dashboard
- [x] Phase 3: Model training and evaluation
- [x] Phase 4: Feature interpretation + project summary

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| Golub files missing / still on fallback | Files not in `data/raw/golub_leukemia/` | Run `python -m src.load_data --check`, then follow [data/README.md](data/README.md) |
| `FileNotFoundError` / format errors from `load_golub_leukemia()` | Incomplete or wrong Golub download | Re-download the four GenePattern files with exact names; use `load_data()` for auto-fallback |
| `ModuleNotFoundError: No module named 'matplotlib'` | `jupyter` running from pyenv/global Python, not `.venv` | `source .venv/bin/activate && pip install -r requirements.txt` then use `python -m jupyter ...` |
| `ImportError: cannot import name 'apply_app_theme'` | Streamlit `pages/` folder conflict with `st.navigation` | Use the `views/` folder layout in this repo (already fixed) |
| `st.navigation was called in an app with a pages/ directory` | Same conflict — do not use a top-level `pages/` folder with custom navigation | Keep view scripts in `views/` only |

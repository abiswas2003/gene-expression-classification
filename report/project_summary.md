# Project Summary

**Gene Expression Classification Pipeline for Cancer Classification**  
Portfolio project for computational science / engineering graduate applications.

## Goal

Build a reproducible Python pipeline that classifies cancer-related samples from
public high-dimensional biological data. The primary scientific target is the
**Golub ALL vs AML leukemia gene-expression benchmark**; when those files are
unavailable, the pipeline falls back to the sklearn breast cancer demo dataset
so the software still runs end-to-end.

## Research question

Can classical machine-learning models separate leukemia subtypes (ALL vs AML)
from microarray gene-expression profiles in a transparent, reproducible workflow
suitable for educational demonstration — and which preprocessing and evaluation
steps matter when sample size is small and the number of features is large?

## Pipeline

1. **Load** — Golub ALL/AML gene expression (`data/raw/golub_leukemia/`) or sklearn fallback  
2. **Preprocess** — stratified train/test split; `StandardScaler` fit on train only  
3. **Explore** — class balance, PCA, feature distributions (notebook + Streamlit)  
4. **Train** — logistic regression (scaled features) and random forest (raw features)  
5. **Evaluate** — accuracy, precision, recall, F1, ROC-AUC, confusion matrices, 5-fold CV  
6. **Interpret** — top genes/features by logistic |coef| and random-forest importance  

## Models

| Model | Features used | Role |
|-------|---------------|------|
| Logistic regression | Standardized | Interpretable linear baseline |
| Random forest (100 trees) | Unscaled | Nonlinear comparison + importance ranks |

`random_state=42` is fixed for reproducibility. No aggressive hyperparameter search
was performed (intentional scope limit for a two-week portfolio).

## Key results (how to read them)

Held-out test metrics and CV scores are written to `results/model_metrics.csv`
and shown on the **Model Results** dashboard page. Feature rankings are in
`results/*_feature_importance.*` and on the **Interpretation** page.

**Caveat:** On Golub, the independent hold-out set is small (~14–15 samples after
an 80/20 split of ~72 samples). Perfect or near-perfect test scores can occur
when class separation is strong **or** when a tiny test set happens to be easy.
Cross-validation and biological caution matter more than a single 1.000 accuracy
number. This project is **educational**, not a clinical diagnostic tool.

## What this demonstrates

- Handling **p ≫ n** biological data (many genes, few samples)  
- Avoiding **data leakage** (scaler and models fit on training data only)  
- Comparing classical ML methods with standard classification metrics  
- Communicating methods and limits clearly for a non-clinical audience  

## How to reproduce

```bash
python -m src.download_golub   # if Golub files are missing
python -m src.load_data --check
python -m src.evaluate         # train + evaluate + interpret
streamlit run app.py
```

## References

1. Golub TR et al. (1999). *Science* 286:531–537.  
2. Broad Institute / GenePattern ALL–AML data (and public mirrors such as KDnuggets course materials).  
3. Pedregosa et al. (2011). Scikit-learn. *JMLR*.  
4. NCI / NIH leukemia overview pages (background only).  

*Full numbered citations appear on the Sources & Limitations page of the app.*

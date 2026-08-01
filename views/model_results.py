from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from views.common import render_footer, render_page_header

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

METRICS_CSV = RESULTS_DIR / "model_metrics.csv"
LR_CONFUSION_PNG = RESULTS_DIR / "logistic_confusion_matrix.png"
RF_CONFUSION_PNG = RESULTS_DIR / "random_forest_confusion_matrix.png"
ROC_CURVE_PNG = RESULTS_DIR / "roc_curve.png"

METRIC_HELP = {
    "Accuracy": "Fraction of all predictions that are correct. Easy to read but can be misleading when classes are imbalanced.",
    "Precision": "Of all samples predicted as positive, how many truly belong to the positive class. High precision means fewer false positives.",
    "Recall": "Of all truly positive samples, how many the model correctly identifies. Also called sensitivity.",
    "F1": "Harmonic mean of precision and recall — a single score that balances both.",
    "ROC-AUC": "Area under the ROC curve. Measures how well the model ranks positive samples above negative ones across all thresholds (1.0 = perfect, 0.5 = chance).",
}


def _results_available() -> bool:
    """True if model training has been run and metrics were saved."""
    return METRICS_CSV.is_file()


render_page_header(
    "Model Results",
    "Compare logistic regression and random forest on held-out test data and cross-validation.",
)

if not _results_available():
    st.info(
        "No model results found yet. Train and evaluate models from the project root:\n\n"
        "```bash\npython -m src.evaluate\n```\n\n"
        "This will save metrics and plots to the `results/` folder, then refresh this page."
    )
    with st.expander("What do the metrics mean?", expanded=False):
        for name, text in METRIC_HELP.items():
            st.markdown(f"**{name}:** {text}")
    render_footer()
    st.stop()

# --- Load saved metrics ---
metrics_df = pd.read_csv(METRICS_CSV)
test_df = metrics_df[metrics_df["split"] == "test"].copy()
cv_mean_df = metrics_df[metrics_df["split"] == "cv_mean"].copy()
cv_std_df = metrics_df[metrics_df["split"] == "cv_std"].copy()

st.markdown("### Model comparison (held-out test set)")
st.caption(
    "Models were trained on the training split only. "
    "Logistic regression used scaled features; random forest used unscaled features."
)

display_cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
test_display = test_df[display_cols].rename(
    columns={
        "model": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
    }
)
for col in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
    test_display[col] = test_display[col].map(lambda x: f"{x:.3f}")

st.dataframe(test_display, use_container_width=True, hide_index=True)

st.markdown("### 5-fold stratified cross-validation (training set)")
st.caption("CV was run on training data only — the test set was not used during cross-validation.")

cv_rows = []
for _, mean_row in cv_mean_df.iterrows():
    std_matches = cv_std_df[cv_std_df["model"] == mean_row["model"]]
    if std_matches.empty:
        continue
    std_row = std_matches.iloc[0]

    def _fmt(mean_val: float, std_val: float) -> str:
        if pd.isna(mean_val):
            return "n/a"
        if pd.isna(std_val):
            return f"{mean_val:.3f}"
        return f"{mean_val:.3f} ± {std_val:.3f}"

    cv_rows.append(
        {
            "Model": mean_row["model"],
            "Accuracy": _fmt(mean_row["accuracy"], std_row["accuracy"]),
            "Precision": _fmt(mean_row["precision"], std_row["precision"]),
            "Recall": _fmt(mean_row["recall"], std_row["recall"]),
            "F1": _fmt(mean_row["f1"], std_row["f1"]),
            "ROC-AUC": _fmt(mean_row["roc_auc"], std_row["roc_auc"]),
        }
    )
st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

with st.expander("What do these metrics mean?", expanded=False):
    for name, text in METRIC_HELP.items():
        st.markdown(f"**{name}:** {text}")
    st.markdown(
        "**Confusion matrix:** Table of true vs predicted class counts "
        "(true negatives, false positives, false negatives, true positives)."
    )

st.markdown("### Confusion matrices (test set)")
col1, col2 = st.columns(2)

with col1:
    if LR_CONFUSION_PNG.is_file():
        st.image(str(LR_CONFUSION_PNG), caption="Logistic Regression", use_container_width=True)
    else:
        st.warning("Logistic regression confusion matrix not found.")

with col2:
    if RF_CONFUSION_PNG.is_file():
        st.image(str(RF_CONFUSION_PNG), caption="Random Forest", use_container_width=True)
    else:
        st.warning("Random forest confusion matrix not found.")

st.markdown("### ROC curve (test set)")
if ROC_CURVE_PNG.is_file():
    st.image(str(ROC_CURVE_PNG), use_container_width=True)
    st.caption(
        "Curves closer to the top-left corner indicate better separation between classes. "
        "The dashed line represents random guessing (AUC = 0.5)."
    )
else:
    st.warning("ROC curve plot not found.")

st.caption(
    "Educational modeling only — not validated for clinical or diagnostic use."
)

render_footer()

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from views.common import render_footer, render_page_header

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

LR_CSV = RESULTS_DIR / "logistic_feature_importance.csv"
RF_CSV = RESULTS_DIR / "random_forest_feature_importance.csv"
LR_PNG = RESULTS_DIR / "logistic_feature_importance.png"
RF_PNG = RESULTS_DIR / "random_forest_feature_importance.png"

TOP_N = 20


def _artifacts_available() -> bool:
    return LR_CSV.is_file() and RF_CSV.is_file()


render_page_header(
    "Interpretation",
    "Which genes or features contribute most to each model’s predictions.",
)

st.markdown(
    """
    Feature importance answers: **which measurements most influence the classifier?**

    - **Logistic regression:** larger absolute coefficient (|coef|) means a stronger
      linear association with the predicted class after standardization.
    - **Random forest:** higher impurity-based importance means the feature was used
      more often / more usefully across trees.

    These rankings are **associative**, not causal. A top gene is not proven to
    *cause* leukemia subtype differences; it is a candidate signal within this dataset.
    """
)

if not _artifacts_available():
    st.info(
        "No interpretation artifacts found yet. From the project root run:\n\n"
        "```bash\npython -m src.interpret\n```\n\n"
        "or regenerate everything with:\n\n"
        "```bash\npython -m src.evaluate\n```"
    )
    render_footer()
    st.stop()

lr_df = pd.read_csv(LR_CSV)
rf_df = pd.read_csv(RF_CSV)

st.markdown("### Logistic regression — top features by |coefficient|")
st.caption(
    "Positive coefficients push predictions toward the model’s positive class "
    "(second sorted label, e.g. AML or malignant)."
)

col_a, col_b = st.columns([1.1, 1])
with col_a:
    show_lr = lr_df.head(TOP_N)[
        ["feature", "coefficient", "abs_coefficient", "direction"]
    ].copy()
    show_lr["coefficient"] = show_lr["coefficient"].map(lambda x: f"{x:.4f}")
    show_lr["abs_coefficient"] = show_lr["abs_coefficient"].map(lambda x: f"{x:.4f}")
    st.dataframe(show_lr, use_container_width=True, hide_index=True)
with col_b:
    if LR_PNG.is_file():
        st.image(str(LR_PNG), use_container_width=True)
    else:
        st.warning("Logistic importance plot not found.")

st.markdown("### Random forest — top features by importance")
st.caption("Importances are relative and sum to 1 across all features.")

col_c, col_d = st.columns([1.1, 1])
with col_c:
    show_rf = rf_df.head(TOP_N)[["feature", "importance"]].copy()
    show_rf["importance"] = show_rf["importance"].map(lambda x: f"{x:.4f}")
    st.dataframe(show_rf, use_container_width=True, hide_index=True)
with col_d:
    if RF_PNG.is_file():
        st.image(str(RF_PNG), use_container_width=True)
    else:
        st.warning("Random forest importance plot not found.")

st.markdown("### How to use these lists")
st.markdown(
    """
    1. Compare overlap between logistic and random-forest top features — shared names
       are stronger candidates for follow-up discussion.
    2. On Golub data, feature names are gene accession IDs (e.g. Affymetrix probes).
    3. On the sklearn fallback, names are cytology measurements (not genes).
    4. Do **not** treat rankings as clinical biomarkers without external validation.
    """
)

st.caption("Educational interpretation only — not medical advice.")
render_footer()

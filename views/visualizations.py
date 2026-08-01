from __future__ import annotations

import streamlit as st

from views.common import (
    get_cached_dataset,
    render_dataset_sidebar,
    render_fallback_warning,
    render_footer,
    render_page_header,
)
from src.dashboard_utils import compute_pca, make_pca_scatter

render_page_header(
    "Visualizations",
    "Explore low-dimensional structure of samples with interactive PCA.",
)

try:
    X, y, meta = get_cached_dataset()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

render_dataset_sidebar(meta)
render_fallback_warning(meta)

st.header("Interactive PCA plot")
st.caption(
    "Principal Component Analysis (PCA) reduces many features to two dimensions "
    "while preserving as much variance as possible."
)

pca_df, explained = compute_pca(X, y)
pc1, pc2 = explained[0], explained[1]

col1, col2, col3 = st.columns(3)
col1.metric("PC1 explained variance", f"{pc1:.1%}")
col2.metric("PC2 explained variance", f"{pc2:.1%}")
col3.metric("Combined (PC1 + PC2)", f"{pc1 + pc2:.1%}")

st.plotly_chart(make_pca_scatter(pca_df, explained), use_container_width=True)

st.markdown(
    """
    ### How to read this plot

    - **Each point** is one sample projected onto the first two principal components.
    - **Distance** between points approximates similarity in the full feature space
      after standardization — closer points tend to have more similar profiles.
    - **Clusters by color** suggest the two classes differ in overall expression
      patterns, but overlap is common when only two components are shown.
    - **Explained variance** shows how much total spread is captured by PC1 and PC2.
      With thousands of genes, two components often explain a modest fraction of
      variance even when classes are separable in higher dimensions.

    ### Important limitation

    PCA is an **exploratory** tool. Separation in this plot does **not** prove
    biological causation, clinical significance, or that any single gene drives
    the observed pattern. Components are mathematical combinations of many features.
    Any predictive claims require separate modeling and rigorous evaluation on held-out data.
    """
)

render_footer()

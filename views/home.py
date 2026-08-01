from __future__ import annotations

import streamlit as st

from views.common import (
    get_cached_dataset,
    render_fallback_warning,
    render_footer,
    render_overview_metrics,
    render_page_header,
)

render_page_header(
    "Cancer Data Explorer",
    "A reproducible pipeline for exploring and classifying high-dimensional "
    "biological sample data.",
)

st.markdown(
    """
    ### Project goal

    This portfolio project builds an end-to-end **computational workflow** for
    cancer-related sample classification using public data. The pipeline covers:

    - loading expression or feature matrices
    - preprocessing and quality checks
    - exploratory visualization
    - machine learning (upcoming phase)
    - interpretation of important features

    The scientific aim is to learn whether measured biological signals differ
    systematically between sample groups — for example, two leukemia subtypes —
    and whether those patterns can support **research-level** classification
    models. This app is for **education and demonstration**, not medical care.
    """
)

try:
    X, y, meta = get_cached_dataset()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

render_fallback_warning(meta)

st.markdown("### Dataset snapshot")
st.caption(
    "Quick counts from the currently loaded dataset. "
    "See **Data Explorer** for interactive charts."
)
render_overview_metrics(X, y, meta)

st.markdown("### Pipeline workflow")

st.code(
    "data loading → preprocessing → visualization → modeling → interpretation",
    language=None,
)

st.markdown(
    """
    | Stage | Purpose in this project |
    |-------|-------------------------|
    | **Data loading** | Import Golub ALL/AML gene expression (or fallback demo data) |
    | **Preprocessing** | Clean, scale, and split samples for fair model evaluation |
    | **Visualization** | Explore class balance, PCA structure, and feature relationships |
    | **Modeling** | Train classifiers such as logistic regression and random forest |
    | **Interpretation** | Identify features that contribute most to predictions |

    ### Intended vs current dataset

    - **Intended dataset:** Golub **ALL/AML leukemia** gene-expression benchmark
      (~72 samples, ~7,129 genes) from the Broad Institute GenePattern repository [2].
    - **Current fallback:** `sklearn.datasets.load_breast_cancer` — cytology
      measurements bundled with scikit-learn so the app runs without downloads.
      This is **not** gene-expression data and will be replaced once Golub files
      are placed in `data/raw/golub_leukemia/`.

    Use the sidebar to navigate sections. Start with **Project Summary** for a
    concise overview, then **Research Background**, **Data Explorer**,
    **Visualizations**, **Model Results**, and **Interpretation**.
    """
)

render_footer()

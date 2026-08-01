"""Shared helpers for Streamlit multipage app."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.dashboard_utils import is_fallback_dataset, prepare_dataset
from src.load_data import load_data

_THEME_CSS_PATH = Path(__file__).resolve().parent / "theme.css"


def apply_app_theme() -> None:
    """Inject global CSS on every rerun (Streamlit wipes styles between reruns)."""
    css = _THEME_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading dataset…")
def get_cached_dataset() -> tuple:
    """Load and cache the project dataset."""
    data = load_data()
    X, y, meta = prepare_dataset(data)
    return X, y, meta


def render_page_header(title: str, subtitle: str = "") -> None:
    """Consistent styled page title and optional subtitle."""
    apply_app_theme()
    st.markdown(f'<p class="page-title">{title}</p>', unsafe_allow_html=True)
    st.markdown('<span class="page-title-accent"></span>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="page-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_footer() -> None:
    """Consistent footer across pages."""
    st.markdown("---")
    st.markdown(
        '<p class="footer-note">Gene Expression Classification Pipeline · '
        "Educational exploration only · Not a clinical or diagnostic tool</p>",
        unsafe_allow_html=True,
    )
    # Inject again at the bottom so styles load after Streamlit's theme CSS
    apply_app_theme()


def render_dataset_sidebar(meta: dict) -> None:
    """Sidebar dataset summary shown on analysis pages."""
    st.sidebar.header("Dataset snapshot")
    st.sidebar.markdown(f"**Source:**  \n{meta['source']}")
    st.sidebar.markdown(f"**Classes:** {', '.join(meta['target_names'])}")
    st.sidebar.markdown(f"**Features:** {len(meta['feature_names'])}")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Intended dataset: Golub ALL/AML leukemia gene expression. "
        "See Sources & Limitations for citations."
    )


def render_fallback_warning(meta: dict) -> None:
    """Warn when sklearn breast cancer fallback is active."""
    if is_fallback_dataset(meta["source"]):
        st.warning(
            "**Fallback dataset active:** The app is currently using "
            "`sklearn.datasets.load_breast_cancer` (tumor cytology measurements, "
            "**not gene expression**). The intended dataset for this project is "
            "the **Golub ALL/AML leukemia gene-expression benchmark**. "
            "Download instructions are in `data/README.md`."
        )


def render_overview_metrics(X, y, meta: dict) -> None:
    """Metric cards for samples, features, and class counts."""
    classes = sorted(y.unique())
    class_counts = {label: int((y == label).sum()) for label in classes}

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Samples", X.shape[0])
    col2.metric("Features", X.shape[1])

    if len(classes) >= 2:
        col3.metric(f"{classes[0]} samples", class_counts.get(classes[0], 0))
        col4.metric(f"{classes[1]} samples", class_counts.get(classes[1], 0))
    elif len(classes) == 1:
        col3.metric(f"{classes[0]} samples", class_counts.get(classes[0], 0))

    st.info(f"**Dataset source:** {meta['source']}")

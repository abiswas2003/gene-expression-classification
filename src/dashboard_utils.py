"""
Helper functions for the Streamlit Cancer Data Explorer dashboard.

Reuses project loaders and preprocessing utilities without duplicating logic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.load_data import FALLBACK_SOURCE
from src.preprocess import split_features_labels, standardize_features

# Blush · rose · lavender chart palette
CHART_PALETTE = ["#D65A8F", "#9B7EC8", "#E891A8", "#B794D4", "#C77DA8"]
CORRELATION_SCALE = [
    [0.0, "#F8D4E4"],
    [0.5, "#FFFFFF"],
    [1.0, "#C4B0E8"],
]


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply consistent soft theme to Plotly figures."""
    fig.update_layout(
        paper_bgcolor="rgba(255, 242, 248, 0.85)",
        plot_bgcolor="rgba(255, 250, 252, 0.95)",
        font={"family": "DM Sans, sans-serif", "color": "#3D2234"},
        title_font={"size": 18, "color": "#2A1624"},
        colorway=CHART_PALETTE,
        margin={"t": 56, "r": 24, "b": 48, "l": 48},
    )
    fig.update_xaxes(gridcolor="#F0D0E0", linecolor="#E8B4CC", tickfont={"color": "#3D2234"})
    fig.update_yaxes(gridcolor="#F0D0E0", linecolor="#E8B4CC", tickfont={"color": "#3D2234"})
    return fig


def is_fallback_dataset(source: str) -> bool:
    """Return True when the sklearn breast cancer fallback is in use."""
    return source == FALLBACK_SOURCE


def prepare_dataset(data: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Extract X, y, and metadata from a load_data() result."""
    X, y = split_features_labels(data)
    meta = {
        "source": data["source"],
        "feature_names": data["feature_names"],
        "target_names": data["target_names"],
    }
    return X, y, meta


def class_distribution_table(y: pd.Series) -> pd.DataFrame:
    """Build class counts and percentages sorted by label."""
    counts = y.value_counts().sort_index()
    total = len(y)
    return pd.DataFrame(
        {
            "class": counts.index,
            "count": counts.values,
            "percentage": (counts.values / total * 100).round(1),
        }
    )


def make_class_distribution_chart(dist: pd.DataFrame) -> go.Figure:
    """Interactive bar chart of class counts with percentage labels."""
    dist = dist.copy()
    dist["label"] = dist.apply(
        lambda row: f"{row['class']}<br>{int(row['count'])} ({row['percentage']:.1f}%)",
        axis=1,
    )
    fig = px.bar(
        dist,
        x="class",
        y="count",
        text="label",
        color="class",
        color_discrete_sequence=CHART_PALETTE,
        title="Class distribution",
        labels={"class": "Class", "count": "Number of samples"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="Class", yaxis_title="Count")
    return style_figure(fig)


def compute_pca(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Standardize features and project to two principal components.

    Uses standardize_features from preprocess.py (fit on full dataset for EDA).
    """
    X_scaled, _, _ = standardize_features(X)
    pca = PCA(n_components=2, random_state=random_state)
    components = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        {
            "sample_index": X.index.astype(str),
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "class": y.values,
        }
    )
    return pca_df, pca.explained_variance_ratio_


def make_pca_scatter(pca_df: pd.DataFrame, explained: np.ndarray) -> go.Figure:
    """Interactive PCA scatter plot colored by class."""
    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="class",
        color_discrete_sequence=CHART_PALETTE,
        hover_data={"sample_index": True, "class": True, "PC1": ":.3f", "PC2": ":.3f"},
        title="PCA projection (2 components)",
        labels={
            "PC1": f"PC1 ({explained[0]:.1%} variance)",
            "PC2": f"PC2 ({explained[1]:.1%} variance)",
        },
    )
    fig.update_traces(marker={"size": 10, "opacity": 0.88, "line": {"width": 1, "color": "#FFFFFF"}})
    fig.update_layout(legend_title_text="Class")
    return style_figure(fig)


def feature_summary_by_class(
    X: pd.DataFrame,
    y: pd.Series,
    feature: str,
) -> pd.DataFrame:
    """Mean and standard deviation of one feature grouped by class."""
    grouped = X.groupby(y)[feature].agg(["mean", "std", "count"]).reset_index()
    grouped.columns = ["class", "mean", "std", "count"]
    return grouped.round(4)


def make_feature_comparison_chart(
    X: pd.DataFrame,
    y: pd.Series,
    feature: str,
    chart_type: str = "box",
) -> go.Figure:
    """Box plot or histogram comparing a feature across classes."""
    plot_df = pd.DataFrame({"value": X[feature].values, "class": y.values})

    if chart_type == "histogram":
        fig = px.histogram(
            plot_df,
            x="value",
            color="class",
            color_discrete_sequence=CHART_PALETTE,
            barmode="overlay",
            opacity=0.65,
            nbins=30,
            title=f"Distribution of {feature}",
            labels={"value": feature, "class": "Class"},
        )
    else:
        fig = px.box(
            plot_df,
            x="class",
            y="value",
            color="class",
            color_discrete_sequence=CHART_PALETTE,
            title=f"{feature} by class",
            labels={"value": feature, "class": "Class"},
        )
        fig.update_layout(showlegend=False)

    return style_figure(fig)


def make_correlation_heatmap(X: pd.DataFrame, features: list[str]) -> go.Figure:
    """Interactive correlation heatmap for selected features."""
    corr = X[features].corr().round(3)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=CORRELATION_SCALE,
        zmin=-1,
        zmax=1,
        title="Feature correlation matrix",
        labels={"color": "Pearson r"},
    )
    fig.update_layout(xaxis_title="", yaxis_title="")
    return style_figure(fig)


def build_preview_frame(X: pd.DataFrame, y: pd.Series, n_rows: int = 20) -> pd.DataFrame:
    """Combine features and labels for preview and CSV export."""
    preview = X.head(n_rows).copy()
    preview.insert(0, "class", y.head(n_rows).values)
    preview.insert(0, "sample_index", X.head(n_rows).index.astype(str))
    return preview.reset_index(drop=True)

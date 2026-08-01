from __future__ import annotations

import streamlit as st

from views.common import (
    get_cached_dataset,
    render_dataset_sidebar,
    render_fallback_warning,
    render_footer,
    render_overview_metrics,
    render_page_header,
)
from src.dashboard_utils import (
    build_preview_frame,
    class_distribution_table,
    feature_summary_by_class,
    make_class_distribution_chart,
    make_correlation_heatmap,
    make_feature_comparison_chart,
)

render_page_header(
    "Data Explorer",
    "Inspect sample counts, class balance, individual features, and correlations.",
)

try:
    X, y, meta = get_cached_dataset()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

render_dataset_sidebar(meta)
render_fallback_warning(meta)

st.header("Dataset overview")
st.caption(
    "Each row is a biological sample; each column is a measured feature "
    "(gene expression value or cytology measurement, depending on the dataset)."
)
render_overview_metrics(X, y, meta)

st.header("Class distribution")
st.caption(
    "Class balance affects model training. Severe imbalance may require "
    "stratified splits or alternative metrics in later modeling phases."
)

dist = class_distribution_table(y)
st.plotly_chart(make_class_distribution_chart(dist), use_container_width=True)
st.dataframe(dist, use_container_width=True, hide_index=True)

st.header("Feature explorer")
st.caption(
    "Compare one feature across classes. In gene expression data, higher or lower "
    "values for specific genes can reflect biological differences between sample types."
)

feature_names = meta["feature_names"]
selected_feature = st.selectbox("Select a feature", feature_names, index=0)
chart_type = st.radio(
    "Chart type",
    options=["box", "histogram"],
    format_func=lambda x: "Box plot" if x == "box" else "Histogram",
    horizontal=True,
)

st.plotly_chart(
    make_feature_comparison_chart(X, y, selected_feature, chart_type=chart_type),
    use_container_width=True,
)

summary = feature_summary_by_class(X, y, selected_feature)
st.markdown(f"**Summary statistics for `{selected_feature}`**")
st.dataframe(summary, use_container_width=True, hide_index=True)

st.header("Correlation explorer")
st.caption(
    "Highly correlated features carry redundant information. "
    "A heatmap helps identify groups of measurements that move together across samples."
)

default_features = feature_names[:5]
selected_corr_features = st.multiselect(
    "Select features (up to 10)",
    options=feature_names,
    default=default_features,
    max_selections=10,
)

if len(selected_corr_features) < 2:
    st.info("Select at least two features to display a correlation heatmap.")
else:
    st.plotly_chart(
        make_correlation_heatmap(X, selected_corr_features),
        use_container_width=True,
    )

st.header("Raw data preview")
with st.expander("View first 20 rows", expanded=False):
    preview = build_preview_frame(X, y, n_rows=20)
    st.dataframe(preview, use_container_width=True, hide_index=True)
    st.download_button(
        label="Download preview as CSV",
        data=preview.to_csv(index=False),
        file_name="cancer_data_preview.csv",
        mime="text/csv",
    )

render_footer()

"""Main entry point — multipage Streamlit navigation."""

from __future__ import annotations

import streamlit as st

from views.common import apply_app_theme

st.set_page_config(
    page_title="Cancer Data Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "About": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page(
            "views/project_summary.py",
            title="Project Summary",
            icon=":material/description:",
        ),
        st.Page(
            "views/research_background.py",
            title="Research Background",
            icon=":material/menu_book:",
        ),
        st.Page("views/terminology.py", title="Terminology", icon=":material/book:"),
    ],
    "Analysis": [
        st.Page(
            "views/data_explorer.py",
            title="Data Explorer",
            icon=":material/analytics:",
        ),
        st.Page(
            "views/visualizations.py",
            title="Visualizations",
            icon=":material/insights:",
        ),
    ],
    "Results": [
        st.Page(
            "views/model_results.py",
            title="Model Results",
            icon=":material/model_training:",
        ),
        st.Page(
            "views/interpretation.py",
            title="Interpretation",
            icon=":material/psychology:",
        ),
    ],
    "Reference": [
        st.Page(
            "views/sources_limitations.py",
            title="Sources & Limitations",
            icon=":material/link:",
        ),
    ],
}

pg = st.navigation(pages)
pg.run()

# Re-apply after page render so styles persist over Streamlit's theme injection
apply_app_theme()

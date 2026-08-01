from __future__ import annotations

from pathlib import Path

import streamlit as st

from views.common import render_footer, render_page_header

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = PROJECT_ROOT / "report" / "project_summary.md"

render_page_header(
    "Project Summary",
    "Short written overview of goals, methods, results, and limitations.",
)

if not SUMMARY_PATH.is_file():
    st.warning(
        f"Summary file not found at `{SUMMARY_PATH}`. "
        "Expected `report/project_summary.md`."
    )
    render_footer()
    st.stop()

summary_text = SUMMARY_PATH.read_text(encoding="utf-8")
st.markdown(summary_text)

st.download_button(
    label="Download project summary (Markdown)",
    data=summary_text,
    file_name="project_summary.md",
    mime="text/markdown",
)

render_footer()

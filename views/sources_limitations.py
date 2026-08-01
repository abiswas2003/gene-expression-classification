from __future__ import annotations

import streamlit as st

from views.common import render_footer, render_page_header

render_page_header(
    "Sources & Limitations",
    "References, dataset citations, and methodological caveats.",
)

st.markdown("### References")

REFERENCES = [
    (
        "[1] Golub TR, Slonim DK, Tamayo P, et al. Molecular classification of "
        "cancer: class discovery and class prediction by gene expression monitoring. "
        "*Science*. 1999;286(5439):531-537. "
        "doi:[10.1126/science.286.5439.531](https://doi.org/10.1126/science.286.5439.531)"
    ),
    (
        "[2] Broad Institute of MIT and Harvard. GenePattern — ALL/AML Leukemia "
        "Data Set. "
        "[https://datasets.genepattern.org/data/all_aml/](https://datasets.genepattern.org/data/all_aml/)"
    ),
    (
        "[3] National Cancer Institute (NIH). Leukemia — Patient information. "
        "[https://www.cancer.gov/types/leukemia](https://www.cancer.gov/types/leukemia)"
    ),
    (
        "[4] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine "
        "Learning in Python. *Journal of Machine Learning Research*. 2011;12:2825-2830. "
        "[https://jmlr.org/papers/v12/pedregosa11a.html](https://jmlr.org/papers/v12/pedregosa11a.html) "
        "(includes the Wisconsin breast cancer dataset bundled as a demo.)"
    ),
    (
        "[5] World Health Organization. Classification of Tumours — Haematolymphoid "
        "Tumours (WHO classification framework for leukemia subtypes). "
        "[https://publications.iarc.who.int/](https://publications.iarc.who.int/)"
    ),
]

for ref in REFERENCES:
    st.markdown(ref)

st.markdown("---")

st.markdown("### Limitations")

st.markdown(
    """
    #### Small sample size

    The Golub benchmark contains on the order of **72 samples** [1][2]. Machine-learning
    models can appear accurate on such cohorts yet fail to generalize. External
    validation on independent cohorts is essential in real research.

    #### High-dimensional data

    Gene-expression matrices often have **far more features than samples** (p >> n).
    This raises the risk of overfitting and makes model interpretation challenging
    without regularization or dimensionality reduction [1].

    #### Risk of overfitting

    With thousands of genes and dozens of samples, models can memorize training
    noise. This project uses train/test splits, standardization, and (planned)
    cross-validation to mitigate — but cannot eliminate — this risk.

    #### Fallback dataset limitations

    When Golub files are unavailable, the app loads **sklearn breast cancer**
    cytology data [4]. That dataset:

    - is **not** gene expression
    - uses different biology and feature semantics
    - serves only as a **pipeline demo** until Golub data is downloaded

    Metrics and visualizations on the fallback dataset **do not** represent
    ALL/AML gene-expression performance.

    #### Not a clinical diagnostic tool

    This application is an **educational portfolio project** for computational
    science coursework. It does **not**:

    - provide medical advice
    - replace laboratory or clinical diagnosis
    - validate models for patient care

    Published leukemia information from NCI [3] is for general background only.
    """
)

st.markdown("---")
st.caption(
    "Inline citations on other pages (e.g., [1], [2], [3]) refer to the numbered "
    "list above."
)

render_footer()

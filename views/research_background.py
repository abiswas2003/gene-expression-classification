from __future__ import annotations

import streamlit as st

from views.common import render_footer, render_page_header

render_page_header(
    "Research Background",
    "Scientific context for gene-expression classification in leukemia research.",
)

st.markdown(
    """
    ### What are ALL and AML?

    **Acute lymphoblastic leukemia (ALL)** and **acute myeloid leukemia (AML)**
    are two major forms of acute leukemia — cancers of blood-forming cells in
    bone marrow [3]. They arise from different lineages of white blood cell
    precursors and can follow different clinical courses. At a high level,
    distinguishing ALL from AML is an important research and clinical
    classification problem because treatment strategies differ.

    This project focuses on the **computational** question of whether gene
    expression profiles from patient samples can separate these groups.

    ### Why gene-expression classification?

    **Gene expression** reflects which genes are active in a cell at a given
    time. Microarrays and related technologies measure expression across thousands
    of genes simultaneously, producing high-dimensional datasets well suited to
    machine learning [1].

    In computational bioscience, expression-based classification helps researchers:

    - discover molecular patterns associated with disease subtypes
    - prioritize genes for follow-up experiments
    - build reproducible predictive models for **research** comparison

    Gene expression does **not** by itself establish causation or clinical
    diagnosis; it provides measurable patterns that models can learn from.

    ### Research question

    > **Can a reproducible machine-learning pipeline classify leukemia samples
    > (ALL vs AML) from gene-expression data, and which preprocessing and
    > evaluation steps are needed when sample size is small and feature
    > dimension is large?**

    This question mirrors the landmark Golub et al. study, which showed that
    expression monitoring could support class discovery and class prediction
    in cancer [1]. Our project implements a simplified, transparent version
    of that workflow for portfolio demonstration.

    ### Related work

    Golub and colleagues analyzed bone marrow samples from leukemia patients
    and identified gene expression signatures that distinguished ALL from AML
    [1]. Their dataset became a standard benchmark in bioinformatics and
    machine learning, and remains available through Broad Institute GenePattern [2].

    *This page summarizes published research for educational purposes. It does
    not provide medical advice or diagnostic guidance.*
    """
)

render_footer()

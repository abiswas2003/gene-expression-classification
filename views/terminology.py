from __future__ import annotations

import streamlit as st

from views.common import render_footer, render_page_header

render_page_header(
    "Terminology",
    "Browse definitions by category — select a term below to read the full entry.",
)

TERM_CATEGORIES: dict[str, dict[str, str]] = {
    "Biology": {
        "Gene": """
**Plain English:** A segment of DNA that carries instructions for making a functional product, usually a protein.

**Technical:** In genomics, a gene is a locus of genomic sequence that is transcribed into RNA and often translated into protein.

**In this project:** Each column in the Golub dataset corresponds to a measured gene (via accession number); in the fallback dataset, columns are cytology measurements instead of genes.
""",
        "Gene expression": """
**Plain English:** How actively a gene is being used in a cell — often described as higher or lower “expression level.”

**Technical:** Quantitative measure of RNA or protein abundance for a gene in a sample, obtained from microarray, RNA-seq, or similar assays.

**In this project:** The Golub dataset provides expression values per gene per sample; these values form the feature matrix **X** for classification.
""",
        "Sample": """
**Plain English:** One biological specimen measured in the study — here, typically a patient tumor sample.

**Technical:** An observation (row) in the data matrix, associated with a label and a vector of feature measurements.

**In this project:** Each row of **X** is one sample; the Golub study uses bone marrow or peripheral blood samples from leukemia patients [1].
""",
        "ALL": """
**Plain English:** Acute lymphoblastic leukemia — a fast-growing leukemia of lymphoid (lymphocyte-related) precursor cells.

**Technical:** A hematologic malignancy of lymphoid progenitors in bone marrow and blood [3].

**In this project:** One of two target classes in the Golub gene-expression benchmark.
""",
        "AML": """
**Plain English:** Acute myeloid leukemia — a fast-growing leukemia of myeloid blood cell precursors.

**Technical:** A hematologic malignancy of myeloid lineage cells [3].

**In this project:** The second target class in the Golub benchmark, paired with ALL for binary classification.
""",
        "Benign and malignant": """
**Plain English:** **Benign** tumors are typically non-cancerous or less aggressive; **malignant** tumors are cancerous and can invade nearby tissue.

**Technical:** Pathological classification based on cell appearance and behavior; in the sklearn breast cancer dataset, these are the two classes.

**In this project:** These labels appear only in the **fallback** dataset. They illustrate binary classification but are not the project's primary gene-expression task.
""",
    },
    "Data & preprocessing": {
        "Feature": """
**Plain English:** One measured variable used as input to a model.

**Technical:** A dimension of the feature space — e.g., expression of one gene or one cytology measurement.

**In this project:** Columns of **X** are features. Golub data has thousands of gene features; the fallback breast cancer dataset has 30 cytology features.
""",
        "Label": """
**Plain English:** The known group or outcome assigned to each sample.

**Technical:** The supervised learning target **y** — class membership for classification problems.

**In this project:** Labels are ALL vs AML (Golub) or malignant vs benign (fallback). Models learn to predict labels from features.
""",
        "Standardization": """
**Plain English:** Rescaling each feature so it has comparable units — typically mean 0 and standard deviation 1.

**Technical:** Z-score transformation: x' = (x − μ) / σ, often fit on training data only to prevent data leakage.

**In this project:** Implemented in `preprocess.py` via `StandardScaler` before PCA and model training.
""",
        "Train/test split": """
**Plain English:** Dividing data into one set for learning patterns and another for checking performance on unseen samples.

**Technical:** Hold-out validation: model parameters are estimated on the training set; generalization is estimated on the held-out test set.

**In this project:** Golub provides a predefined train/independent split; the fallback dataset uses an 80/20 stratified split in preprocessing.
""",
        "Stratification": """
**Plain English:** Splitting data so each subset keeps roughly the same proportion of each class.

**Technical:** Stratified sampling preserves class distribution across train and test partitions.

**In this project:** Used in `create_train_test_split()` so rare classes are represented in both training and evaluation sets.
""",
        "PCA": """
**Plain English:** A method to summarize many variables with a few new “combined” variables that capture the largest patterns of variation.

**Technical:** Principal Component Analysis — orthogonal linear projection maximizing retained variance in lower-dimensional space.

**In this project:** Used in **Visualizations** to display samples in 2D and assess whether classes separate visually.
""",
        "Explained variance": """
**Plain English:** The fraction of total spread in the data captured by each principal component.

**Technical:** Ratio of eigenvalue for component k to sum of all eigenvalues; reported as a percentage for PC1, PC2, etc.

**In this project:** Displayed under the PCA plot. Low combined variance in two dimensions is expected when thousands of genes are compressed to 2D.
""",
        "Correlation": """
**Plain English:** How strongly two features tend to increase or decrease together across samples.

**Technical:** Pearson correlation coefficient r ∈ [-1, 1] measuring linear association between feature pairs.

**In this project:** The correlation heatmap in **Data Explorer** highlights redundant or co-regulated measurements.
""",
        "Class imbalance": """
**Plain English:** When one class has many more samples than another.

**Technical:** Skewed prior class distribution that can bias accuracy and require stratified splits or metrics beyond raw accuracy.

**In this project:** Class balance is shown in metric cards and bar charts; small Golub cohorts make imbalance especially important to monitor [1].
""",
    },
    "Modeling & metrics": {
        "Logistic regression": """
**Plain English:** A linear model that estimates the probability of belonging to each class.

**Technical:** Generalized linear model with logit link; coefficients indicate direction and magnitude of feature influence on log-odds.

**In this project:** Planned baseline classifier in the modeling phase — interpretable and common for high-dimensional bioinformatics tasks.
""",
        "Random forest": """
**Plain English:** An ensemble of decision trees that vote on the predicted class.

**Technical:** Bagged collection of trees trained on bootstrap samples and random feature subsets; reduces variance vs single trees.

**In this project:** Planned comparison model; useful for nonlinear patterns and feature importance rankings (upcoming phase).
""",
        "Precision": """
**Plain English:** Of all samples predicted as positive, how many truly belong to the positive class.

**Technical:** Precision = TP / (TP + FP).

**In this project:** Will be reported on **Model Results** when classifiers are trained; important when false positives are costly.
""",
        "Recall / sensitivity": """
**Plain English:** Of all truly positive samples, how many the model correctly identifies.

**Technical:** Recall = TP / (TP + FN); also called sensitivity.

**In this project:** Complements precision on imbalanced or small datasets like Golub [1].
""",
        "Specificity": """
**Plain English:** Of all truly negative samples, how many the model correctly rules out.

**Technical:** Specificity = TN / (TN + FP).

**In this project:** Will be discussed alongside recall when evaluating binary ALL vs AML classifiers.
""",
        "F1 score": """
**Plain English:** A single score balancing precision and recall.

**Technical:** Harmonic mean: F1 = 2 · (precision · recall) / (precision + recall).

**In this project:** Useful summary metric when classes are imbalanced or sample counts are small.
""",
        "ROC-AUC": """
**Plain English:** Measures how well a model ranks positive samples above negative ones across all decision thresholds.

**Technical:** Area under the receiver operating characteristic curve (true positive rate vs false positive rate).

**In this project:** Planned evaluation metric on **Model Results** for comparing logistic regression, random forest, and other classifiers.
""",
    },
}

category = st.radio(
    "Category",
    options=list(TERM_CATEGORIES.keys()),
    horizontal=True,
    label_visibility="collapsed",
)

terms_in_category = sorted(TERM_CATEGORIES[category].keys())

col_filter, col_select = st.columns([1, 2])
with col_filter:
    search = st.text_input(
        "Filter terms",
        placeholder="Type to search…",
        label_visibility="visible",
    )
with col_select:
    filtered_terms = (
        [t for t in terms_in_category if search.lower() in t.lower()]
        if search.strip()
        else terms_in_category
    )
    if not filtered_terms:
        filtered_terms = terms_in_category
        st.caption("No matches — showing all terms in this category.")
    selected_term = st.selectbox(
        "Select a term",
        options=filtered_terms,
        index=0,
    )

chips_html = "".join(
    f'<span class="term-index-chip">{term}</span>' for term in terms_in_category
)
st.markdown(chips_html, unsafe_allow_html=True)

definition = TERM_CATEGORIES[category][selected_term].strip()

with st.container(border=True):
    st.markdown(f"### {selected_term}")
    st.markdown(definition)

with st.expander("View all terms in this category", expanded=False):
    for term_name in terms_in_category:
        st.markdown(f"**{term_name}**")
        st.markdown(TERM_CATEGORIES[category][term_name].strip())
        st.markdown("---")

render_footer()

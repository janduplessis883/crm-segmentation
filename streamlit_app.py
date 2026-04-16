from __future__ import annotations

import io
import os
from datetime import date
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples

from merge_crm_datasets import merge_dataframes
from segmentation_utils import (
    AGE_COLUMN,
    CLUSTER_COLUMN,
    ID_COLUMN,
    PCA_1_COLUMN,
    PCA_2_COLUMN,
    TSNE_1_COLUMN,
    TSNE_2_COLUMN,
    build_embedding_dataframe,
    cluster_overview,
    get_default_feature_columns,
    get_feature_candidates,
    load_dataset,
    prepare_feature_matrix,
    prepare_patient_dataset,
    run_agglomerative_segmentation,
    run_dbscan_segmentation,
    run_kmeans_segmentation,
    sanitize_for_app,
)


st.set_page_config(page_title="CRM Segmentation Explorer", layout="wide")
CACHE_VERSION = "cluster-characteristics-v3-tsne3d"
SAMPLE_DATA_PATH = "data/crm_sample_app_data.csv"
DEFAULT_SYSTMONE_MARKDOWN = """# SystmOne Extraction Instructions

## Required exports

- `crm_demographic.csv`
- `crm_disease.csv`

## Demographic extract

- Export one row per patient where possible
- Include `NHS number`
- Include date of birth and the demographic columns used by the app
- Save as CSV

## Disease-register extract

- Export `NHS number`
- Include all disease register columns in the standard CRM format
- Save as CSV

## Notes

- The app expects the standard CRM column headers
- The app will merge on `NHS number`
- Direct identifiers such as names, email address, and telephone number are dropped before clustering
"""


def build_cluster_bullets(cluster_label, cluster_rows: pd.DataFrame) -> list[str]:
    if cluster_rows.empty:
        return []

    cluster_size = int(cluster_rows["cluster_size"].iloc[0])
    cluster_share = float(cluster_rows["cluster_share"].iloc[0])
    bullets = [f"Size: {cluster_size} patients, {cluster_share:.1%} of the cohort"]

    top_numeric = cluster_rows[
        (cluster_rows["feature_type"] == "numeric") & (cluster_rows["score"] >= 0.1)
    ].head(1)
    if not top_numeric.empty:
        row = top_numeric.iloc[0]
        bullets.append(
            f"{row['feature_label'].title()}: {row['descriptor']} than overall, "
            f"{row['cluster_value']:.1f} vs {row['overall_value']:.1f}"
        )

    top_binary = cluster_rows[
        (cluster_rows["feature_type"] == "binary")
        & (cluster_rows["cluster_value"] >= 0.1)
        & (cluster_rows["descriptor"] == "enriched")
        & (cluster_rows["score"] >= 0.2)
        & (cluster_rows["relative_value"] >= 1.1)
    ].head(3)
    for _, row in top_binary.iterrows():
        bullets.append(
            f"Condition enrichment: `{row['feature']}` is {row['cluster_value']:.0%} vs "
            f"{row['overall_value']:.0%} overall, `{row['relative_value']:.1f}x` higher"
        )

    top_categorical = cluster_rows[
        (cluster_rows["feature_type"] == "categorical")
        & (cluster_rows["cluster_value"] >= 0.35)
        & (cluster_rows["score"] >= 0.1)
    ].head(1)
    if not top_categorical.empty:
        row = top_categorical.iloc[0]
        bullets.append(
            f"Most common {row['feature_label']}: `{row['comparison_value']}`, "
            f"{row['cluster_value']:.0%} vs {row['overall_value']:.0%} overall"
        )

    return bullets


@st.cache_data(show_spinner=False)
def load_raw_dataset(path: str) -> pd.DataFrame:
    return sanitize_for_app(load_dataset(path))


@st.cache_data(show_spinner=False)
def load_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", dtype="string")


@st.cache_data(show_spinner=False)
def load_uploaded_merged_dataset(file_bytes: bytes) -> pd.DataFrame:
    dataframe = pd.read_csv(io.BytesIO(file_bytes))
    return sanitize_for_app(dataframe)


@st.cache_data(show_spinner=False)
def merge_uploaded_crm_datasets(
    demographic_bytes: bytes,
    disease_bytes: bytes,
) -> pd.DataFrame:
    demographic_df = load_uploaded_csv(demographic_bytes)
    disease_df = load_uploaded_csv(disease_bytes)
    return sanitize_for_app(merge_dataframes(demographic_df, disease_df))


@st.cache_data(show_spinner=False)
def prepare_dataset(path: str, aggregate_patients: bool, reference_date: str | None) -> pd.DataFrame:
    raw_df = sanitize_for_app(load_dataset(path))
    return prepare_patient_dataset(
        raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date,
    )


@st.cache_data(show_spinner=False)
def prepare_dataset_from_df(
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
) -> pd.DataFrame:
    return prepare_patient_dataset(
        raw_df.copy(),
        aggregate_patients=aggregate_patients,
        reference_date=reference_date,
    )


@st.cache_data(show_spinner=False)
def build_cached_embeddings(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    tsne_perplexity: float | None,
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    return build_embedding_dataframe(
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        tsne_perplexity=tsne_perplexity,
    )


@st.cache_data(show_spinner=False)
def build_cached_feature_matrix(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    return prepare_feature_matrix(prepared_df, list(feature_columns)).transformed_matrix


@st.cache_data(show_spinner=False)
def build_cached_tsne_3d(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    tsne_perplexity: float,
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    feature_matrix = prepare_feature_matrix(prepared_df, list(feature_columns)).transformed_matrix
    safe_perplexity = min(float(tsne_perplexity), max(1.0, len(feature_matrix) - 1))
    tsne_coordinates = TSNE(
        n_components=3,
        perplexity=safe_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(feature_matrix)

    tsne_3d_df = prepared_df.copy()
    tsne_3d_df["tsne_3d_1"] = tsne_coordinates[:, 0]
    tsne_3d_df["tsne_3d_2"] = tsne_coordinates[:, 1]
    tsne_3d_df["tsne_3d_3"] = tsne_coordinates[:, 2]
    return tsne_3d_df


def infer_elbow_value(k_values: list[int], distortions: list[float]) -> int | None:
    if len(k_values) < 3:
        return None

    points = np.column_stack([k_values, distortions])
    start_point = points[0]
    end_point = points[-1]
    line_vector = end_point - start_point
    line_length = np.linalg.norm(line_vector)
    if line_length == 0:
        return None

    distances = np.abs(
        line_vector[0] * (start_point[1] - points[:, 1])
        - (start_point[0] - points[:, 0]) * line_vector[1]
    ) / line_length
    interior_distances = distances[1:-1]
    if len(interior_distances) == 0:
        return None

    return int(k_values[int(np.argmax(interior_distances)) + 1])


@st.cache_data(show_spinner=False)
def build_cached_kmeans_elbow(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    k_start: int,
    k_end: int,
):
    feature_matrix = build_cached_feature_matrix(
        cache_version=cache_version,
        raw_df=raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date,
        feature_columns=feature_columns,
    )
    k_values = list(range(int(k_start), int(k_end) + 1))
    distortions: list[float] = []
    for cluster_count in k_values:
        model = KMeans(n_clusters=cluster_count, n_init=20, random_state=42)
        model.fit(feature_matrix)
        distortions.append(float(model.inertia_))

    return k_values, distortions, infer_elbow_value(k_values, distortions)


@st.cache_data(show_spinner=False)
def build_cached_silhouette_plot_data(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    cluster_labels: tuple[int, ...],
):
    feature_matrix = build_cached_feature_matrix(
        cache_version=cache_version,
        raw_df=raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date,
        feature_columns=feature_columns,
    )
    labels = np.asarray(cluster_labels)
    valid_mask = labels != -1
    valid_labels = labels[valid_mask]

    if valid_mask.sum() < 2 or len(np.unique(valid_labels)) < 2:
        return pd.DataFrame(columns=["cluster_label", "silhouette_value"]), None

    sample_scores = silhouette_samples(feature_matrix[valid_mask], valid_labels)
    silhouette_df = (
        pd.DataFrame(
            {
                "cluster_label": valid_labels,
                "silhouette_value": sample_scores,
            }
        )
        .sort_values(["cluster_label", "silhouette_value"])
        .reset_index(drop=True)
    )
    return silhouette_df, float(sample_scores.mean())


def build_agglomerative_linkage_matrix(
    children: np.ndarray,
    distances: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    counts = np.zeros(children.shape[0], dtype=float)
    for index, merge in enumerate(children):
        merge_count = 0.0
        for child_index in merge:
            if child_index < n_samples:
                merge_count += 1.0
            else:
                merge_count += counts[child_index - n_samples]
        counts[index] = merge_count

    return np.column_stack([children, distances, counts]).astype(float)


def get_agglomerative_cut_distance(
    distances: np.ndarray,
    n_clusters: int,
) -> float | None:
    if n_clusters <= 1 or n_clusters > len(distances) + 1:
        return None
    return float(distances[-(n_clusters - 1)]) if n_clusters > 1 else None


@st.cache_data(show_spinner=False)
def run_cached_dbscan(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    eps: float,
    min_samples: int,
    metric: str,
    tsne_perplexity: float | None,
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    return run_dbscan_segmentation(
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        eps=eps,
        min_samples=min_samples,
        metric=metric,
        tsne_perplexity=tsne_perplexity,
    )


@st.cache_data(show_spinner=False)
def run_cached_agglomerative(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    n_clusters: int,
    linkage: str,
    metric: str,
    tsne_perplexity: float | None,
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    return run_agglomerative_segmentation(
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
        tsne_perplexity=tsne_perplexity,
    )


@st.cache_data(show_spinner=False)
def run_cached_kmeans(
    cache_version: str,
    raw_df: pd.DataFrame,
    aggregate_patients: bool,
    reference_date: str | None,
    feature_columns: tuple[str, ...],
    n_clusters: int,
    tsne_perplexity: float | None,
):
    prepared_df = prepare_dataset_from_df(raw_df, aggregate_patients, reference_date)
    return run_kmeans_segmentation(
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        n_clusters=n_clusters,
        tsne_perplexity=tsne_perplexity,
    )


st.title("CRM segmentation explorer")
st.caption("Compare clustering strategies and inspect the same patient space through PCA and t-SNE.")

with st.expander("Read Me First", expanded=False, icon=":material/menu_book:"):
    with st.expander("SystmOne Data Extraction", expanded=False, icon=":material/download:"):
        st.markdown(
            """
### Temporary SystmOne extraction notes

- Export **`crm_demographic.csv`** from SystmOne with **`NHS number`** and the standard demographic columns.
- Export **`crm_disease.csv`** from SystmOne with **`NHS number`** and the standard CRM disease-register columns.
- Save both files as **CSV**.
- Upload both files into the app using the two upload fields when **sample data** is turned off.
- The app will **merge on NHS number**, **drop direct identifiers**, and then run the clustering workflow.

Replace this temporary text with the final extraction instructions when ready.
"""
        )

    with st.expander("Unsupervised Clustering of CRM Data", expanded=False, icon=":material/article:"):
        st.markdown(
            """
### Unsupervised Clustering of Cardiovascular-Renal-Metabolic Patient Data

The summary below rewrites the previous findings in Markdown format and includes the reference titles provided.

#### 1. Cluster analysis of cardiorenal-syndrome patients

- **Data and method**: Researchers used the French national medico-administrative PMSI database (13,665 patients with heart failure and chronic kidney disease). They applied agglomerative hierarchical clustering using Ward's method with squared Euclidean distance to baseline clinical variables to identify phenotypic subgroups.
- **Phenogroups identified**:
  - **Vascular-diabetes cluster**: Patients with high rates of diabetes and peripheral or coronary artery disease.
  - **Vascular cluster**: Older patients with prevalent atrial fibrillation and valvular heart disease.
  - **Metabolic cluster**: Predominantly diabetic, dyslipidaemic and obese patients.
  - **Low-vascular cluster**: The largest group, characterised by fewer vascular comorbidities.
- **Clinical outcomes**: The vascular cluster was associated with the highest risk of cardiovascular death, while the metabolic cluster was linked to an elevated risk of kidney replacement therapy.

#### 2. Unsupervised clustering of longitudinal EHR measurements

- **Methodology**: A Cleveland Clinic team compared 30 unsupervised clustering algorithms combining different assignment methods, centroid computations and distance metrics on simulated datasets built from body mass index, systolic blood pressure and random glucose. They found dynamic time warping with Partition Around Medoids (PAM) centroids performed best.
- **Application**: The best algorithm was applied to a paediatric cohort. Clustering revealed BMI trajectories associated with differing risks of metabolic syndrome, demonstrating how unsupervised methods can uncover clinically relevant patterns in irregularly sampled EHR data.

#### 3. Clustering unstructured clinical notes in heart-failure patients

- **Approach**: A *Scientific Reports* study used natural-language processing to convert symptoms and complaints in unstructured clinical notes into vector representations and then clustered heart-failure patients based on complaint similarity.
- **Findings**: Clustering produced a hierarchy of subgroups with distinctive manifestations of heart failure. Enrichment analysis showed that clusters corresponded to familiar etiologies and comorbidities, including ischemic heart disease, atrial fibrillation, obesity, hypertension, diabetes and chronic kidney disease. This hypothesis-free method provides a data-driven framework for classifying complex syndromes.

#### 4. Phenotyping heart-failure patients with recovered ejection fraction

- **Data and method**: In a cohort of 889 patients whose left-ventricular ejection fraction (LVEF) recovered from less than or equal to 35% to greater than or equal to 50%, researchers used the Partition Around Medoids (PAM) algorithm with Gower distance and silhouette analysis to determine an optimal seven-cluster solution.
- **Cluster characteristics**: Each cluster was defined by distinct combinations of comorbidities. For example, Cluster 2 consisted entirely of patients with diabetes, while other clusters were characterised by atrial fibrillation, ischemic heart disease or device therapy.
- **Outcomes**: Survival analysis showed significant differences in mortality between clusters.

#### 5. Multimorbidity trajectory analysis from UK primary-care data

- **Framework**: The M2Traj framework analysed electronic health records from 3.3 million individuals in the UK Clinical Practice Research Datalink. It used latent class analysis to learn clusters of co-occurring conditions within age- and sex-stratified groups.
- **Trajectories**: Similar clusters across successive age bands were merged using hierarchical clustering to define 39 multimorbidity profiles, capturing cardiovascular and cardiometabolic patterns. Transitions between profiles were tracked to reconstruct life-course trajectories, revealing persistent disease patterns and critical transition points.

#### 6. Other cardiovascular-related clustering studies

- **Rheumatoid arthritis cohort**: An ACR abstract applied hierarchical clustering on principal components derived from clinical and demographic data in 951 rheumatoid-arthritis patients, identifying four clusters with differing cardiovascular risk profiles and comorbidities.
- **Additional examples**: Numerous studies have used unsupervised clustering to phenotype heart-failure patients, such as latent class analysis or proteomic studies, and to characterise multimorbidity in large healthcare datasets. These efforts highlight the potential to identify vascular-dominant, metabolic-dominant or low-vascular phenotypes and associate them with outcomes and treatment responses.

#### References

1. **Unsupervised Cluster Analysis in Patients with Cardiorenal Syndromes** (*J Clin Med*, 2024) - Description of cardiorenal clusters and associated outcomes.
2. **Unsupervised clustering of longitudinal clinical measurements in EHR** (*PLOS Digital Health*, 2024) - Comparison of 30 clustering algorithms and application to paediatric BMI trajectories.
3. **Multiscale classification of heart failure phenotypes** (*Scientific Reports*, 2020) - NLP-based clustering of unstructured clinical notes to identify heart-failure phenotypes.
4. **Unsupervised cluster analysis of patients with recovered LV ejection fraction** (*PLOS One*, 2021) - Partition-around-medoids clustering of patients with recovered LVEF.
5. **M2Traj: Data-Driven Framework for Multimorbidity Trajectory** (*KDD*, 2018) - Latent class and hierarchical clustering of multimorbidity profiles in 3.3 million primary-care records.
6. **Clustering analysis to phenotype cardiovascular risk in rheumatoid arthritis** (*ACR abstract*, 2024) - Hierarchical clustering to identify rheumatoid-arthritis phenogroups with different cardiovascular risk.
"""
        )

    with st.expander("About DBSCAN", expanded=False, icon=":material/bubble_chart:"):
        st.markdown(
            """
- **What it does:** DBSCAN is a **density-based clustering method**. It groups patients who sit in dense areas of the data and labels patients outside those dense areas as **noise**.
- **Why that can be useful:** it can detect groups of patients with a shared clinical pattern without forcing every patient into a segment.
- **What to look for:** clusters with a clear pattern in **risk scores**, **disease prevalence**, or **demographics** can be useful. A large number of noise patients usually means the data does not form very tight groups under the current settings.
- **Main limitation:** DBSCAN is very sensitive to **`eps`** and **`min_samples`**. Small parameter changes can produce very different cluster counts.
- **Another limitation:** it works best when groups are **dense and clearly separated**. If the population changes gradually rather than forming obvious pockets, many patients may be left as noise.
- **Practical warning:** being labelled as **noise** does not mean the patient is invalid or clinically unimportant. It only means they do not strongly resemble a larger group under the chosen settings.
"""
        )
        _, video_column, _ = st.columns([1, 2, 1])
        with video_column:
            st.video("https://youtu.be/WoR_crzMAhQ?si=fgho823HygcXexOn", width="stretch")

    with st.expander("About Agglomerative Clustering", expanded=False, icon=":material/account_tree:"):
        st.markdown(
            """
- **What it does:** agglomerative clustering is a **hierarchical method**. It starts with each patient as their own group and then repeatedly merges the most similar patients or groups.
- **Why that can be useful:** it always assigns every patient to a cluster, which is often easier for **service planning**, **resource discussions**, or **operational segmentation**.
- **What to look for:** check whether the resulting groups have sensible clinical themes, such as **high cardiovascular burden**, **CKD-heavy groups**, or **lower-risk younger cohorts**.
- **Main limitation:** you must choose the **number of clusters** in advance. If that number is poorly chosen, the resulting groups may feel artificial.
- **Another limitation:** because every patient is forced into a cluster, some patients may be grouped with others even when they are only weakly similar.
- **Practical warning:** these clusters are best treated as **broad similarity groups**, not as fixed disease categories or formal risk strata.
"""
        )
        _, video_column, _ = st.columns([1, 2, 1])
        with video_column:
            st.video("https://youtu.be/7xHsRkOdVwo?si=ab9yAHTXEYyNrEYy", width="stretch")

    with st.expander("About K-means", expanded=False, icon=":material/scatter_plot:"):
        st.markdown(
            """
- **What it does:** K-means creates a chosen number of clusters and assigns each patient to the cluster with the nearest **average profile**.
- **Why that can be useful:** it is **fast**, **stable**, and often a good baseline method for broad segmentation.
- **What to look for:** use the **elbow plot** as a guide for a sensible number of clusters, then check whether each cluster has a meaningful **clinical**, **risk**, or **operational** story.
- **Main limitation:** you must decide the **number of clusters** beforehand, and different values of `k` can produce different narratives.
- **Another limitation:** K-means works best when groups are relatively **compact** and **roughly balanced**. It is less suited to unusual patients or irregularly shaped groups.
- **Practical warning:** K-means always places every patient into a cluster, even if some patients sit between groups. A tidy-looking result is not always a clinically trustworthy one.
"""
        )
        _, video_column, _ = st.columns([1, 2, 1])
        with video_column:
            st.video("https://youtu.be/dyG9cj5RKL0?si=K6660vHxC5T_t2xn", width="stretch")

    with st.expander("About PCA and t-SNE", expanded=False, icon=":material/insights:"):
        st.markdown(
            """
- **What they do:** PCA and t-SNE are **dimensionality reduction methods**. They compress many patient features into 2D or 3D views so overall structure is easier to inspect visually.
- **Why that can be useful:** they help you see whether the clusters look **well separated**, **partly overlapping**, or **mixed together**.
- **PCA:** PCA captures the **largest sources of overall variation** in the dataset. It is useful for seeing the main broad structure of the population.
- **t-SNE:** t-SNE focuses more on **local neighbourhood structure**, so it is often better at showing smaller groups or subtle separation.
- **What to look for:** tight and separated groups suggest a clearer segmentation; heavy overlap suggests the clusters may be weaker or less distinct.
- **Main limitation:** these are **visual summaries**, not proof that a cluster is clinically meaningful.
- **Another limitation:** t-SNE is sensitive to parameter choices such as **perplexity**, so the picture can change even when the raw data stays the same.
- **Practical warning:** distances on PCA or t-SNE plots should be interpreted carefully. Points that look far apart on screen are not always equally far apart in a clinically meaningful sense.
"""
        )
        _, video_column, _ = st.columns([1, 2, 1])
        with video_column:
            st.video("https://youtu.be/b-AvYLqLWd0?si=qtXrqeUakQ7t-aVv", width="stretch")

with st.sidebar:
    st.header("Dataset")
    use_sample_data = st.toggle("Load sample data", value=True)
    if use_sample_data:
        st.caption(f"Using `{SAMPLE_DATA_PATH}`")
        input_path = SAMPLE_DATA_PATH
        demographic_upload = None
        disease_upload = None
        merged_upload = None
    else:
        demographic_upload = st.file_uploader("Upload crm_demographic.csv", type=["csv"])
        disease_upload = st.file_uploader("Upload crm_disease.csv", type=["csv"])
        merged_upload = st.file_uploader("Or upload a merged CSV", type=["csv"])
        input_path = st.text_input("Or use local merged CSV path", value="data/crm_merged.csv")
    aggregate_patients = st.checkbox("Collapse to one row per NHS number", value=True)
    reference_date_value = st.date_input("Reference date for age", value=date.today())
    tsne_perplexity = st.slider("t-SNE perplexity", min_value=5, max_value=50, value=30, step=1)

try:
    if use_sample_data:
        raw_df = load_raw_dataset(input_path)
    elif demographic_upload is not None and disease_upload is not None:
        raw_df = merge_uploaded_crm_datasets(
            demographic_upload.getvalue(),
            disease_upload.getvalue(),
        )
    elif merged_upload is not None:
        raw_df = load_uploaded_merged_dataset(merged_upload.getvalue())
    else:
        raw_df = load_raw_dataset(input_path)

    prepared_df = prepare_dataset_from_df(
        raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date_value.isoformat(),
    )
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()


feature_candidates = get_feature_candidates(prepared_df)
default_features = [
    column for column in get_default_feature_columns(prepared_df) if column in feature_candidates
]

selected_features = st.sidebar.multiselect(
    "Feature columns",
    options=feature_candidates,
    default=default_features,
    help="Identifiers and raw date_of_birth are excluded by default. age_years is derived automatically.",
)

if not selected_features:
    st.warning("Select at least one feature column to continue.")
    st.stop()

with st.sidebar:
    st.header("Clustering")
    clustering_method = st.radio(
        "Method",
        options=["dbscan", "agglomerative", "kmeans"],
        format_func=lambda value: {
            "dbscan": "DBSCAN",
            "agglomerative": "Agglomerative",
            "kmeans": "K-means",
        }[value],
    )

    if clustering_method == "dbscan":
        eps = st.slider("eps", min_value=0.1, max_value=5.0, value=1.5, step=0.1)
        min_samples = st.slider("min_samples", min_value=3, max_value=50, value=10, step=1)
        dbscan_metric = st.selectbox("Distance metric", options=["euclidean", "manhattan", "cosine"], index=0)
    elif clustering_method == "agglomerative":
        n_clusters = st.slider("n_clusters", min_value=2, max_value=20, value=8, step=1)
        linkage = st.selectbox("Linkage", options=["average", "complete", "single", "ward"], index=0)
        metric_options = ["euclidean"] if linkage == "ward" else ["cosine", "euclidean", "manhattan"]
        agglomerative_metric = st.selectbox("Distance metric", options=metric_options, index=0)
    else:
        kmeans_clusters = st.slider("n_clusters", min_value=2, max_value=20, value=8, step=1)
        elbow_k_range = st.slider(
            "Elbow k range",
            min_value=2,
            max_value=20,
            value=(2, 12),
            step=1,
        )

try:
    embedding_df, embedding_artifacts = build_cached_embeddings(
        cache_version=CACHE_VERSION,
        raw_df=raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date_value.isoformat(),
        feature_columns=tuple(selected_features),
        tsne_perplexity=float(tsne_perplexity),
    )
except Exception as exc:
    st.error(f"Embedding generation failed: {exc}")
    st.stop()

try:
    tsne_3d_df = build_cached_tsne_3d(
        cache_version=CACHE_VERSION,
        raw_df=raw_df,
        aggregate_patients=aggregate_patients,
        reference_date=reference_date_value.isoformat(),
        feature_columns=tuple(selected_features),
        tsne_perplexity=float(tsne_perplexity),
    )
except Exception as exc:
    st.error(f"3D t-SNE generation failed: {exc}")
    st.stop()

try:
    if clustering_method == "dbscan":
        artifacts = run_cached_dbscan(
            cache_version=CACHE_VERSION,
            raw_df=raw_df,
            aggregate_patients=aggregate_patients,
            reference_date=reference_date_value.isoformat(),
            feature_columns=tuple(selected_features),
            eps=float(eps),
            min_samples=int(min_samples),
            metric=dbscan_metric,
            tsne_perplexity=float(tsne_perplexity),
        )
    elif clustering_method == "agglomerative":
        artifacts = run_cached_agglomerative(
            cache_version=CACHE_VERSION,
            raw_df=raw_df,
            aggregate_patients=aggregate_patients,
            reference_date=reference_date_value.isoformat(),
            feature_columns=tuple(selected_features),
            n_clusters=int(n_clusters),
            linkage=linkage,
            metric=agglomerative_metric,
            tsne_perplexity=float(tsne_perplexity),
        )
    else:
        artifacts = run_cached_kmeans(
            cache_version=CACHE_VERSION,
            raw_df=raw_df,
            aggregate_patients=aggregate_patients,
            reference_date=reference_date_value.isoformat(),
            feature_columns=tuple(selected_features),
            n_clusters=int(kmeans_clusters),
            tsne_perplexity=float(tsne_perplexity),
        )
except Exception as exc:
    st.error(f"Segmentation failed: {exc}")
    st.stop()

overview = cluster_overview(artifacts.cluster_summary)
cluster_narratives = getattr(artifacts, "cluster_narratives", pd.DataFrame(columns=["cluster_label", "summary"]))
cluster_characteristics = getattr(artifacts, "cluster_characteristics", pd.DataFrame())

metric_columns = st.columns(5)
metric_columns[0].metric("Rows clustered", overview["total_rows"])
metric_columns[1].metric("Clusters found", overview["cluster_count"])
metric_columns[2].metric("Noise points", overview["noise_count"])
metric_columns[3].metric("Noise share", f"{overview['noise_share_pct']}%")
metric_columns[4].metric("Silhouette", "n/a" if artifacts.silhouette is None else f"{artifacts.silhouette:.4f}")

with st.expander("Dataset overview", expanded=False, icon=":material/table_view:"):
    overview_columns = st.columns(3)
    overview_columns[0].write(f"Raw rows: {len(raw_df):,}")
    overview_columns[1].write(f"Prepared rows: {len(prepared_df):,}")
    overview_columns[2].write(f"Feature count: {len(selected_features):,}")
    st.dataframe(prepared_df.head(10), use_container_width=True)

with st.expander("Cluster summaries", expanded=True, icon=":material/summarize:"):
    if cluster_characteristics.empty and cluster_narratives.empty:
        st.info("No cluster summaries are available for the current feature set.")
    else:
        if not cluster_characteristics.empty:
            for cluster_label, cluster_rows in cluster_characteristics.groupby("cluster_label", sort=True):
                st.markdown(f"**Cluster {cluster_label}**")
                bullets = build_cluster_bullets(cluster_label, cluster_rows)
                if bullets:
                    st.markdown("\n".join(f"- {bullet}" for bullet in bullets))
                else:
                    st.info("No summary bullets are available for this cluster.")
        else:
            for _, row in cluster_narratives.iterrows():
                st.markdown(f"**Cluster {row['cluster_label']}**")
                st.write(row["summary"])

hover_columns = [column for column in [ID_COLUMN, AGE_COLUMN, "sex", "ethnicity_category"] if column in artifacts.result_df.columns]
scatter_df = artifacts.result_df.copy()
scatter_df["cluster_label_text"] = scatter_df[CLUSTER_COLUMN].astype(str)
tsne_3d_plot_df = tsne_3d_df.copy()
tsne_3d_plot_df["cluster_label_text"] = scatter_df["cluster_label_text"].values

pca_cluster_figure = px.scatter(
    scatter_df,
    x=PCA_1_COLUMN,
    y=PCA_2_COLUMN,
    color="cluster_label_text",
    hover_data=hover_columns,
    title=f"{artifacts.method_name.title()} clusters on PCA",
)
pca_cluster_figure.update_traces(marker={"size": 8, "opacity": 0.75})

tsne_cluster_figure = px.scatter(
    scatter_df,
    x=TSNE_1_COLUMN,
    y=TSNE_2_COLUMN,
    color="cluster_label_text",
    hover_data=hover_columns,
    title=f"{artifacts.method_name.title()} clusters on t-SNE",
)
tsne_cluster_figure.update_traces(marker={"size": 8, "opacity": 0.75})

size_figure = px.bar(
    artifacts.cluster_summary,
    x="cluster_label",
    y="patient_count",
    color="is_noise",
    color_discrete_map={True: "#9ca3af", False: "#2563eb"},
    title="Cluster sizes",
)

embedding_pca_figure = px.scatter(
    embedding_df,
    x=PCA_1_COLUMN,
    y=PCA_2_COLUMN,
    title="PCA view of the patient space",
    opacity=0.7,
)
embedding_tsne_figure = px.scatter(
    embedding_df,
    x=TSNE_1_COLUMN,
    y=TSNE_2_COLUMN,
    title="t-SNE view of the patient space",
    opacity=0.7,
)
embedding_tsne_3d_figure = px.scatter_3d(
    tsne_3d_plot_df,
    x="tsne_3d_1",
    y="tsne_3d_2",
    z="tsne_3d_3",
    color="cluster_label_text",
    hover_data=hover_columns,
    title=f"{artifacts.method_name.title()} clusters on 3D t-SNE",
)
embedding_tsne_3d_figure.update_traces(marker={"size": 3, "opacity": 0.7})

row_one = st.columns(2)
row_one[0].plotly_chart(pca_cluster_figure, use_container_width=True, key="cluster_pca_chart")
row_one[1].plotly_chart(tsne_cluster_figure, use_container_width=True, key="cluster_tsne_chart")

row_two = st.columns(2)
row_two[0].plotly_chart(size_figure, use_container_width=True, key="cluster_size_chart")

if artifacts.k_distance is not None:
    k_distance_figure = px.line(
        x=list(range(1, len(artifacts.k_distance) + 1)),
        y=artifacts.k_distance,
        labels={"x": "Sorted patient index", "y": "Distance to kth nearest neighbor"},
        title="k-distance plot",
    )
    row_two[1].plotly_chart(k_distance_figure, use_container_width=True, key="k_distance_chart")
else:
    row_two[1].plotly_chart(embedding_pca_figure, use_container_width=True, key="embedding_pca_fallback_chart")

if (
    clustering_method == "agglomerative"
    and artifacts.agglomerative_children is not None
    and artifacts.agglomerative_distances is not None
):
    with st.expander("Agglomerative dendrogram", expanded=True, icon=":material/account_tree:"):
        sample_count = len(artifacts.prepared_df)
        linkage_matrix = build_agglomerative_linkage_matrix(
            artifacts.agglomerative_children,
            artifacts.agglomerative_distances,
            sample_count,
        )
        truncate_merge_count = min(40, sample_count - 1) if sample_count > 80 else None
        cut_distance = get_agglomerative_cut_distance(
            artifacts.agglomerative_distances,
            int(n_clusters),
        )

        fig, ax = plt.subplots(figsize=(12, 5.5))
        dendrogram_kwargs = {
            "ax": ax,
            "leaf_rotation": 90,
            "leaf_font_size": 8,
        }
        if truncate_merge_count is not None:
            dendrogram_kwargs.update(
                {
                    "truncate_mode": "lastp",
                    "p": truncate_merge_count,
                    "show_leaf_counts": True,
                }
            )
        dendrogram(linkage_matrix, **dendrogram_kwargs)
        if cut_distance is not None:
            ax.axhline(cut_distance, color="#dc2626", linestyle="--", linewidth=1.5)
        ax.set_title("Agglomerative clustering dendrogram")
        ax.set_xlabel("Cluster merges" if truncate_merge_count is not None else "Patients")
        ax.set_ylabel("Linkage distance")
        ax.grid(alpha=0.15)
        st.pyplot(fig, use_container_width=True)
        if truncate_merge_count is not None:
            st.caption(
                f"Showing the last {truncate_merge_count} merges for readability. "
                f"The red line marks the current cut for {int(n_clusters)} clusters."
            )
        elif cut_distance is not None:
            st.caption(f"The red line marks the current cut for {int(n_clusters)} clusters.")
        plt.close(fig)
elif clustering_method == "agglomerative":
    st.info("Dendrogram data is unavailable for the current agglomerative clustering backend.")

if clustering_method == "kmeans":
    with st.expander("K-means diagnostics", expanded=True, icon=":material/show_chart:"):
        k_values, distortions, elbow_value = build_cached_kmeans_elbow(
            cache_version=CACHE_VERSION,
            raw_df=raw_df,
            aggregate_patients=aggregate_patients,
            reference_date=reference_date_value.isoformat(),
            feature_columns=tuple(selected_features),
            k_start=int(elbow_k_range[0]),
            k_end=int(elbow_k_range[1]),
        )
        silhouette_df, average_silhouette = build_cached_silhouette_plot_data(
            cache_version=CACHE_VERSION,
            raw_df=raw_df,
            aggregate_patients=aggregate_patients,
            reference_date=reference_date_value.isoformat(),
            feature_columns=tuple(selected_features),
            cluster_labels=tuple(artifacts.result_df[CLUSTER_COLUMN].astype(int).tolist()),
        )

        diagnostic_columns = st.columns(2)

        with diagnostic_columns[0]:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(k_values, distortions, marker="o", linewidth=2)
            ax.set_xlabel("Number of clusters (k)")
            ax.set_ylabel("Distortion (inertia)")
            ax.set_title("K-means elbow plot")
            ax.grid(alpha=0.2)
            if elbow_value is not None:
                ax.axvline(elbow_value, color="#dc2626", linestyle="--", linewidth=1.5)
            st.pyplot(fig, use_container_width=True)
            if elbow_value is not None:
                st.caption(f"The elbow heuristic suggests k = {elbow_value}.")
            else:
                st.caption("The elbow heuristic did not identify a single clear elbow in the selected range.")
            plt.close(fig)

        with diagnostic_columns[1]:
            if silhouette_df.empty or average_silhouette is None:
                st.info("Silhouette data is unavailable for the current K-means configuration.")
            else:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                cluster_labels = sorted(silhouette_df["cluster_label"].unique().tolist())
                color_positions = np.linspace(0, 1, max(len(cluster_labels), 2))
                y_lower = 10

                for index, cluster_label in enumerate(cluster_labels):
                    cluster_values = silhouette_df.loc[
                        silhouette_df["cluster_label"] == cluster_label,
                        "silhouette_value",
                    ].to_numpy()
                    cluster_size = len(cluster_values)
                    y_upper = y_lower + cluster_size
                    color = plt.cm.tab20(color_positions[index])
                    ax.fill_betweenx(
                        np.arange(y_lower, y_upper),
                        0,
                        cluster_values,
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.8,
                    )
                    ax.text(-0.08, y_lower + (cluster_size / 2), str(cluster_label), va="center")
                    y_lower = y_upper + 10

                lower_limit = min(-0.1, float(silhouette_df["silhouette_value"].min()) - 0.05)
                upper_limit = max(1.0, float(silhouette_df["silhouette_value"].max()) + 0.05)
                ax.axvline(average_silhouette, color="#dc2626", linestyle="--", linewidth=1.5)
                ax.set_xlim([lower_limit, upper_limit])
                ax.set_xlabel("Silhouette coefficient")
                ax.set_ylabel("Cluster")
                ax.set_title(f"Silhouette plot for k = {int(kmeans_clusters)}")
                ax.set_yticks([])
                ax.grid(axis="x", alpha=0.2)
                st.pyplot(fig, use_container_width=True)
                st.caption(
                    f"The red line marks the average silhouette score for the current solution: "
                    f"{average_silhouette:.4f}."
                )
                plt.close(fig)

row_three = st.columns(2)
row_three[0].plotly_chart(embedding_pca_figure, use_container_width=True, key="embedding_pca_chart")
row_three[1].plotly_chart(embedding_tsne_figure, use_container_width=True, key="embedding_tsne_chart")

st.plotly_chart(embedding_tsne_3d_figure, use_container_width=True, key="embedding_tsne_3d_chart")

if not artifacts.disease_profile.empty:
    heatmap_figure = px.imshow(
        artifacts.disease_profile.transpose(),
        aspect="auto",
        color_continuous_scale="Blues",
        labels={"x": "cluster", "y": "disease", "color": "share"},
        title="Disease prevalence by cluster",
    )
    st.plotly_chart(heatmap_figure, use_container_width=True, key="disease_heatmap_chart")

profile_tabs = st.tabs(
    [
        "Segmented data",
        "Cluster summary",
        "Characteristics",
        "Numeric profile",
        "Categorical profile",
        "Embeddings",
    ]
)

with profile_tabs[0]:
    download_name = f"crm_{artifacts.method_name}_segmented.csv"
    st.download_button(
        "Download segmented CSV",
        data=artifacts.result_df.to_csv(index=False).encode("utf-8"),
        file_name=download_name,
        mime="text/csv",
    )
    st.dataframe(artifacts.result_df, use_container_width=True)

with profile_tabs[1]:
    st.dataframe(artifacts.cluster_summary, use_container_width=True)

with profile_tabs[2]:
    if cluster_characteristics.empty:
        st.info("No cluster-characteristics table is available for the current configuration.")
    else:
        st.dataframe(cluster_characteristics, use_container_width=True)

with profile_tabs[3]:
    if artifacts.numeric_profile.empty:
        st.info("No numeric features were selected.")
    else:
        st.dataframe(artifacts.numeric_profile, use_container_width=True)

with profile_tabs[4]:
    if artifacts.categorical_profile.empty:
        st.info("No categorical features were selected.")
    else:
        st.dataframe(artifacts.categorical_profile, use_container_width=True)

with profile_tabs[5]:
    st.download_button(
        "Download embedding CSV",
        data=embedding_df.to_csv(index=False).encode("utf-8"),
        file_name="crm_embeddings.csv",
        mime="text/csv",
    )
    st.dataframe(embedding_df[[column for column in embedding_df.columns if column in [ID_COLUMN, PCA_1_COLUMN, PCA_2_COLUMN, TSNE_1_COLUMN, TSNE_2_COLUMN]]], use_container_width=True)

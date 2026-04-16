from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COLUMN = "nhs_number"
CLUSTER_COLUMN = "segment_label"
CLUSTER_TYPE_COLUMN = "segment_type"
CLUSTER_METHOD_COLUMN = "segment_method"
PCA_1_COLUMN = "pca_1"
PCA_2_COLUMN = "pca_2"
TSNE_1_COLUMN = "tsne_1"
TSNE_2_COLUMN = "tsne_2"
AGE_COLUMN = "age_years"

IDENTIFIER_COLUMNS = {
    ID_COLUMN,
    "first_name",
    "surname",
    "email_address",
    "preferred_telephone_number",
}
APP_IDENTIFIER_DROP_COLUMNS = {
    "first_name",
    "surname",
    "email_address",
    "preferred_telephone_number",
}
KNOWN_NUMERIC_COLUMNS = {
    ID_COLUMN,
    "chads2_score",
    "chadsvasc_score",
    "source_row_count",
}
NON_CLUSTERING_COLUMNS = {
    "date_of_birth",
    "source_row_count",
    PCA_1_COLUMN,
    PCA_2_COLUMN,
    TSNE_1_COLUMN,
    TSNE_2_COLUMN,
    CLUSTER_COLUMN,
    CLUSTER_TYPE_COLUMN,
    CLUSTER_METHOD_COLUMN,
}


@dataclass
class FeatureMatrixArtifacts:
    transformed_matrix: np.ndarray
    numeric_columns: list[str]
    categorical_columns: list[str]
    binary_columns: list[str]


@dataclass
class EmbeddingArtifacts:
    pca_coordinates: np.ndarray
    pca_explained_variance_ratio: np.ndarray
    tsne_coordinates: np.ndarray


@dataclass
class SegmentationArtifacts:
    method_name: str
    prepared_df: pd.DataFrame
    feature_columns: list[str]
    result_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    numeric_profile: pd.DataFrame
    categorical_profile: pd.DataFrame
    disease_profile: pd.DataFrame
    cluster_characteristics: pd.DataFrame
    cluster_narratives: pd.DataFrame
    silhouette: float | None
    k_distance: np.ndarray | None
    embeddings: EmbeddingArtifacts
    agglomerative_children: np.ndarray | None = None
    agglomerative_distances: np.ndarray | None = None


DBSCANArtifacts = SegmentationArtifacts


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def sanitize_for_app(dataframe: pd.DataFrame) -> pd.DataFrame:
    sanitized = dataframe.drop(columns=list(APP_IDENTIFIER_DROP_COLUMNS), errors="ignore").copy()
    for column in KNOWN_NUMERIC_COLUMNS:
        if column in sanitized.columns:
            sanitized[column] = pd.to_numeric(sanitized[column], errors="coerce")
    return sanitized


def first_non_null(series: pd.Series):
    non_null = series.dropna()
    if non_null.empty:
        return np.nan
    return non_null.iloc[0]


def infer_binary_columns(dataframe: pd.DataFrame) -> list[str]:
    binary_columns: list[str] = []

    for column in dataframe.columns:
        values = set(dataframe[column].dropna().unique().tolist())
        if values and values.issubset({0, 1, 0.0, 1.0, "0", "1", True, False}):
            binary_columns.append(column)

    return binary_columns


def add_age_years(
    dataframe: pd.DataFrame,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    result = dataframe.copy()
    reference = (
        pd.Timestamp(reference_date).normalize()
        if reference_date
        else pd.Timestamp.today().normalize()
    )
    dates_of_birth = pd.to_datetime(
        result["date_of_birth"],
        errors="coerce",
        format="%d-%b-%y",
    )
    future_mask = dates_of_birth > reference
    if future_mask.any():
        dates_of_birth.loc[future_mask] = dates_of_birth.loc[future_mask] - pd.DateOffset(years=100)
    result[AGE_COLUMN] = ((reference - dates_of_birth).dt.days / 365.25).round(1)
    return result


def aggregate_patient_level(dataframe: pd.DataFrame) -> pd.DataFrame:
    if ID_COLUMN not in dataframe.columns:
        raise KeyError(f"Expected '{ID_COLUMN}' column in the input data.")

    binary_columns = set(infer_binary_columns(dataframe.drop(columns=[ID_COLUMN], errors="ignore")))
    aggregation: dict[str, str | callable] = {}

    for column in dataframe.columns:
        if column == ID_COLUMN:
            continue
        aggregation[column] = "max" if column in binary_columns else first_non_null

    grouped = dataframe.groupby(ID_COLUMN, dropna=False, as_index=False).agg(aggregation)
    row_counts = (
        dataframe.groupby(ID_COLUMN, dropna=False)
        .size()
        .reset_index(name="source_row_count")
    )
    return grouped.merge(row_counts, on=ID_COLUMN, how="left")


def prepare_patient_dataset(
    dataframe: pd.DataFrame,
    aggregate_patients: bool = True,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    prepared = aggregate_patient_level(dataframe) if aggregate_patients else dataframe.copy()
    prepared = add_age_years(prepared, reference_date=reference_date)
    return prepared


def get_feature_candidates(dataframe: pd.DataFrame) -> list[str]:
    return [
        column
        for column in dataframe.columns
        if column not in IDENTIFIER_COLUMNS and column not in NON_CLUSTERING_COLUMNS
    ]


def get_default_feature_columns(dataframe: pd.DataFrame) -> list[str]:
    feature_candidates = get_feature_candidates(dataframe)
    binary_columns = set(infer_binary_columns(dataframe[feature_candidates]))
    numeric_defaults = [
        column
        for column in (AGE_COLUMN, "chads2_score", "chadsvasc_score")
        if column in feature_candidates
    ]

    categorical_defaults: list[str] = []
    for column in feature_candidates:
        if column in binary_columns or column in numeric_defaults:
            continue
        if pd.api.types.is_numeric_dtype(dataframe[column]):
            continue
        cardinality = dataframe[column].nunique(dropna=True)
        if 1 < cardinality <= 20:
            categorical_defaults.append(column)

    binary_defaults = [column for column in feature_candidates if column in binary_columns]
    return numeric_defaults + categorical_defaults + binary_defaults


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def prepare_feature_matrix(
    dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
) -> FeatureMatrixArtifacts:
    missing_columns = [column for column in feature_columns if column not in dataframe.columns]
    if missing_columns:
        raise KeyError(f"Feature columns not found: {', '.join(missing_columns)}")

    feature_frame = dataframe[list(feature_columns)].copy()
    feature_frame = feature_frame.astype(object)
    feature_frame = feature_frame.where(pd.notna(feature_frame), np.nan)
    binary_columns = infer_binary_columns(feature_frame)
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(feature_frame[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", _make_one_hot_encoder()),
                    ]
                ),
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError("No valid feature columns were supplied for clustering.")

    preprocessor = ColumnTransformer(transformers=transformers)
    transformed_matrix = np.asarray(preprocessor.fit_transform(feature_frame))
    return FeatureMatrixArtifacts(
        transformed_matrix=transformed_matrix,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        binary_columns=binary_columns,
    )


def _compute_pca_coordinates(
    transformed_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples, n_features = transformed_matrix.shape
    components = min(2, n_samples, n_features)

    if components == 0:
        raise ValueError("The transformed feature matrix is empty.")

    if components == 1:
        pca = PCA(n_components=1, random_state=42)
        component_1 = pca.fit_transform(transformed_matrix).ravel()
        coordinates = np.column_stack([component_1, np.zeros_like(component_1)])
        explained_variance = np.array([pca.explained_variance_ratio_[0], 0.0])
        return coordinates, explained_variance

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(transformed_matrix)
    return coordinates, pca.explained_variance_ratio_


def _compute_tsne_coordinates(
    transformed_matrix: np.ndarray,
    perplexity: float | None = None,
) -> np.ndarray:
    n_samples = len(transformed_matrix)
    if n_samples < 2:
        return np.column_stack([np.zeros(n_samples), np.zeros(n_samples)])

    safe_perplexity = perplexity or min(30.0, max(5.0, (n_samples - 1) / 3))
    safe_perplexity = min(safe_perplexity, max(1.0, n_samples - 1))

    tsne = TSNE(
        n_components=2,
        perplexity=safe_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    return tsne.fit_transform(transformed_matrix)


def compute_embeddings(
    transformed_matrix: np.ndarray,
    tsne_perplexity: float | None = None,
) -> EmbeddingArtifacts:
    pca_coordinates, explained_variance_ratio = _compute_pca_coordinates(transformed_matrix)
    tsne_coordinates = _compute_tsne_coordinates(transformed_matrix, perplexity=tsne_perplexity)
    return EmbeddingArtifacts(
        pca_coordinates=pca_coordinates,
        pca_explained_variance_ratio=explained_variance_ratio,
        tsne_coordinates=tsne_coordinates,
    )


def _compute_k_distance(
    transformed_matrix: np.ndarray,
    min_samples: int,
    metric: str,
) -> np.ndarray:
    n_neighbors = max(2, min(min_samples, len(transformed_matrix)))
    neighbors = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    neighbors.fit(transformed_matrix)
    distances, _ = neighbors.kneighbors(transformed_matrix)
    return np.sort(distances[:, -1])


def _cluster_mode(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return ""
    modes = non_null.mode()
    if modes.empty:
        return ""
    return str(modes.iloc[0])


def _sorted_cluster_summary(result_df: pd.DataFrame) -> pd.DataFrame:
    cluster_summary = (
        result_df[CLUSTER_COLUMN]
        .value_counts(dropna=False)
        .rename_axis(CLUSTER_COLUMN)
        .reset_index(name="patient_count")
    )
    cluster_summary["cluster_label"] = cluster_summary[CLUSTER_COLUMN].astype(str)
    cluster_summary["is_noise"] = cluster_summary[CLUSTER_COLUMN] == -1
    cluster_summary = cluster_summary.sort_values(
        by=["is_noise", CLUSTER_COLUMN],
        ascending=[True, True],
    ).reset_index(drop=True)
    return cluster_summary


def _build_profiles(
    result_df: pd.DataFrame,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    disease_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    numeric_profile = pd.DataFrame()
    if numeric_columns:
        numeric_profile = (
            result_df.groupby(CLUSTER_COLUMN)[list(numeric_columns)]
            .mean(numeric_only=True)
            .round(3)
            .reset_index()
            .sort_values(CLUSTER_COLUMN)
        )

    categorical_profile = pd.DataFrame()
    if categorical_columns:
        categorical_profile = (
            result_df.groupby(CLUSTER_COLUMN)[list(categorical_columns)]
            .agg(_cluster_mode)
            .reset_index()
            .sort_values(CLUSTER_COLUMN)
        )

    disease_profile = pd.DataFrame()
    if disease_columns:
        disease_profile = (
            result_df.groupby(CLUSTER_COLUMN)[list(disease_columns)]
            .mean(numeric_only=True)
            .round(3)
            .sort_index()
        )

    return numeric_profile, categorical_profile, disease_profile


def _humanize_feature_name(feature_name: str) -> str:
    return feature_name.replace("_", " ")


def _build_cluster_characteristics(
    result_df: pd.DataFrame,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    binary_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_count = len(result_df)
    continuous_numeric_columns = [
        column for column in numeric_columns if column not in set(binary_columns)
    ]
    rows: list[dict[str, object]] = []

    for cluster_label, cluster_df in result_df.groupby(CLUSTER_COLUMN, dropna=False):
        cluster_size = len(cluster_df)
        cluster_share = cluster_size / overall_count if overall_count else 0.0

        for column in continuous_numeric_columns:
            cluster_values = pd.to_numeric(cluster_df[column], errors="coerce")
            overall_values = pd.to_numeric(result_df[column], errors="coerce")
            cluster_mean = float(cluster_values.mean()) if not cluster_values.dropna().empty else np.nan
            overall_mean = float(overall_values.mean()) if not overall_values.dropna().empty else np.nan
            mean_diff = cluster_mean - overall_mean if pd.notna(cluster_mean) and pd.notna(overall_mean) else np.nan
            relative_diff = (
                mean_diff / overall_mean
                if pd.notna(mean_diff) and pd.notna(overall_mean) and overall_mean != 0
                else np.nan
            )
            importance = abs(relative_diff) if pd.notna(relative_diff) else abs(mean_diff) if pd.notna(mean_diff) else 0.0
            rows.append(
                {
                    "cluster_label": cluster_label,
                    "cluster_size": cluster_size,
                    "cluster_share": round(cluster_share, 4),
                    "feature": column,
                    "feature_label": _humanize_feature_name(column),
                    "feature_type": "numeric",
                    "cluster_value": round(cluster_mean, 4) if pd.notna(cluster_mean) else np.nan,
                    "overall_value": round(overall_mean, 4) if pd.notna(overall_mean) else np.nan,
                    "comparison_value": round(mean_diff, 4) if pd.notna(mean_diff) else np.nan,
                    "relative_value": round(relative_diff, 4) if pd.notna(relative_diff) else np.nan,
                    "score": round(float(importance), 4),
                    "descriptor": "higher" if pd.notna(mean_diff) and mean_diff >= 0 else "lower",
                }
            )

        for column in binary_columns:
            cluster_values = pd.to_numeric(cluster_df[column], errors="coerce")
            overall_values = pd.to_numeric(result_df[column], errors="coerce")
            cluster_prevalence = float(cluster_values.mean()) if not cluster_values.dropna().empty else np.nan
            overall_prevalence = float(overall_values.mean()) if not overall_values.dropna().empty else np.nan
            prevalence_diff = (
                cluster_prevalence - overall_prevalence
                if pd.notna(cluster_prevalence) and pd.notna(overall_prevalence)
                else np.nan
            )
            lift = (
                cluster_prevalence / overall_prevalence
                if pd.notna(cluster_prevalence) and pd.notna(overall_prevalence) and overall_prevalence > 0
                else np.nan
            )
            importance = abs(lift - 1.0) if pd.notna(lift) else abs(prevalence_diff) if pd.notna(prevalence_diff) else 0.0
            rows.append(
                {
                    "cluster_label": cluster_label,
                    "cluster_size": cluster_size,
                    "cluster_share": round(cluster_share, 4),
                    "feature": column,
                    "feature_label": _humanize_feature_name(column),
                    "feature_type": "binary",
                    "cluster_value": round(cluster_prevalence, 4) if pd.notna(cluster_prevalence) else np.nan,
                    "overall_value": round(overall_prevalence, 4) if pd.notna(overall_prevalence) else np.nan,
                    "comparison_value": round(prevalence_diff, 4) if pd.notna(prevalence_diff) else np.nan,
                    "relative_value": round(lift, 4) if pd.notna(lift) else np.nan,
                    "score": round(float(importance), 4),
                    "descriptor": "enriched" if pd.notna(prevalence_diff) and prevalence_diff >= 0 else "less common",
                }
            )

        for column in categorical_columns:
            cluster_series = cluster_df[column].dropna()
            overall_series = result_df[column].dropna()
            if cluster_series.empty or overall_series.empty:
                continue

            mode_value = cluster_series.mode().iloc[0]
            cluster_share_for_value = float((cluster_series == mode_value).mean())
            overall_share_for_value = float((overall_series == mode_value).mean())
            lift = (
                cluster_share_for_value / overall_share_for_value
                if overall_share_for_value > 0
                else np.nan
            )
            importance = abs(lift - 1.0) if pd.notna(lift) else 0.0
            rows.append(
                {
                    "cluster_label": cluster_label,
                    "cluster_size": cluster_size,
                    "cluster_share": round(cluster_share, 4),
                    "feature": column,
                    "feature_label": _humanize_feature_name(column),
                    "feature_type": "categorical",
                    "cluster_value": round(cluster_share_for_value, 4),
                    "overall_value": round(overall_share_for_value, 4),
                    "comparison_value": mode_value,
                    "relative_value": round(lift, 4) if pd.notna(lift) else np.nan,
                    "score": round(float(importance), 4),
                    "descriptor": "dominant category",
                }
            )

    characteristics_df = pd.DataFrame(rows)
    if characteristics_df.empty:
        return characteristics_df, pd.DataFrame(columns=["cluster_label", "summary"])

    characteristics_df = characteristics_df.sort_values(
        by=["cluster_label", "score"],
        ascending=[True, False],
    ).reset_index(drop=True)

    narrative_rows: list[dict[str, object]] = []
    for cluster_label, cluster_rows in characteristics_df.groupby("cluster_label", sort=True):
        cluster_size = int(cluster_rows["cluster_size"].iloc[0])
        cluster_share = float(cluster_rows["cluster_share"].iloc[0])

        summary_parts = [
            f"Cluster {cluster_label} contains {cluster_size} patients ({cluster_share:.1%} of the cohort)."
        ]

        top_numeric = cluster_rows[
            (cluster_rows["feature_type"] == "numeric") & (cluster_rows["score"] >= 0.1)
        ].head(1)
        if not top_numeric.empty:
            row = top_numeric.iloc[0]
            summary_parts.append(
                f"{row['feature_label'].title()} is {row['descriptor']} than overall "
                f"({row['cluster_value']:.1f} vs {row['overall_value']:.1f})."
            )

        top_binary = cluster_rows[
            (cluster_rows["feature_type"] == "binary")
            & (cluster_rows["cluster_value"] >= 0.1)
            & (cluster_rows["score"] >= 0.2)
            & (cluster_rows["descriptor"] == "enriched")
            & (cluster_rows["relative_value"] >= 1.1)
        ].head(2)
        if not top_binary.empty:
            binary_descriptions = []
            for _, row in top_binary.iterrows():
                binary_descriptions.append(
                    f"{row['feature_label']} ({row['cluster_value']:.0%} vs {row['overall_value']:.0%}, {row['relative_value']:.1f}x)"
                )
            summary_parts.append(
                "Key enriched conditions: " + ", ".join(binary_descriptions) + "."
            )

        top_categorical = cluster_rows[
            (cluster_rows["feature_type"] == "categorical")
            & (cluster_rows["cluster_value"] >= 0.35)
            & (cluster_rows["score"] >= 0.1)
        ].head(1)
        if not top_categorical.empty:
            row = top_categorical.iloc[0]
            summary_parts.append(
                f"The most common {row['feature_label']} is '{row['comparison_value']}' "
                f"({row['cluster_value']:.0%} of the cluster vs {row['overall_value']:.0%} overall)."
            )

        narrative_rows.append(
            {
                "cluster_label": cluster_label,
                "cluster_size": cluster_size,
                "cluster_share": round(cluster_share, 4),
                "summary": " ".join(summary_parts),
            }
        )

    return characteristics_df, pd.DataFrame(narrative_rows)


def _safe_silhouette(
    transformed_matrix: np.ndarray,
    labels: np.ndarray,
) -> float | None:
    unique_labels = [label for label in np.unique(labels) if label != -1]
    if len(unique_labels) < 2:
        return None

    valid_mask = labels != -1
    if valid_mask.sum() < 2:
        return None

    return float(round(silhouette_score(transformed_matrix[valid_mask], labels[valid_mask]), 4))


def _build_result_df(
    prepared_df: pd.DataFrame,
    labels: np.ndarray,
    method_name: str,
    embeddings: EmbeddingArtifacts,
) -> pd.DataFrame:
    result_df = prepared_df.copy()
    result_df[CLUSTER_COLUMN] = labels
    result_df[CLUSTER_TYPE_COLUMN] = np.where(labels == -1, "noise", "cluster")
    result_df[CLUSTER_METHOD_COLUMN] = method_name
    result_df[PCA_1_COLUMN] = embeddings.pca_coordinates[:, 0]
    result_df[PCA_2_COLUMN] = embeddings.pca_coordinates[:, 1]
    result_df[TSNE_1_COLUMN] = embeddings.tsne_coordinates[:, 0]
    result_df[TSNE_2_COLUMN] = embeddings.tsne_coordinates[:, 1]
    return result_df


def run_dbscan_segmentation(
    prepared_df: pd.DataFrame,
    feature_columns: Sequence[str],
    eps: float = 1.5,
    min_samples: int = 10,
    metric: str = "euclidean",
    tsne_perplexity: float | None = None,
) -> SegmentationArtifacts:
    feature_artifacts = prepare_feature_matrix(prepared_df, feature_columns)
    embeddings = compute_embeddings(
        feature_artifacts.transformed_matrix,
        tsne_perplexity=tsne_perplexity,
    )

    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    labels = model.fit_predict(feature_artifacts.transformed_matrix)
    result_df = _build_result_df(prepared_df, labels, "dbscan", embeddings)
    cluster_summary = _sorted_cluster_summary(result_df)

    disease_columns = [
        column for column in feature_columns if column in feature_artifacts.binary_columns
    ]
    numeric_profile, categorical_profile, disease_profile = _build_profiles(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )
    cluster_characteristics, cluster_narratives = _build_cluster_characteristics(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )

    return SegmentationArtifacts(
        method_name="dbscan",
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        result_df=result_df,
        cluster_summary=cluster_summary,
        numeric_profile=numeric_profile,
        categorical_profile=categorical_profile,
        disease_profile=disease_profile,
        cluster_characteristics=cluster_characteristics,
        cluster_narratives=cluster_narratives,
        silhouette=_safe_silhouette(feature_artifacts.transformed_matrix, labels),
        k_distance=_compute_k_distance(
            feature_artifacts.transformed_matrix,
            min_samples=min_samples,
            metric=metric,
        ),
        embeddings=embeddings,
    )


def _make_agglomerative_model(
    n_clusters: int,
    linkage: str,
    metric: str,
) -> AgglomerativeClustering:
    kwargs = {
        "n_clusters": n_clusters,
        "linkage": linkage,
        "compute_distances": True,
    }
    if linkage == "ward":
        metric = "euclidean"

    try:
        return AgglomerativeClustering(metric=metric, **kwargs)
    except TypeError:
        try:
            return AgglomerativeClustering(affinity=metric, **kwargs)
        except TypeError:
            kwargs.pop("compute_distances", None)
            try:
                return AgglomerativeClustering(metric=metric, **kwargs)
            except TypeError:
                return AgglomerativeClustering(affinity=metric, **kwargs)


def run_agglomerative_segmentation(
    prepared_df: pd.DataFrame,
    feature_columns: Sequence[str],
    n_clusters: int = 8,
    linkage: str = "average",
    metric: str = "cosine",
    tsne_perplexity: float | None = None,
) -> SegmentationArtifacts:
    feature_artifacts = prepare_feature_matrix(prepared_df, feature_columns)
    embeddings = compute_embeddings(
        feature_artifacts.transformed_matrix,
        tsne_perplexity=tsne_perplexity,
    )

    model = _make_agglomerative_model(
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
    )
    labels = model.fit_predict(feature_artifacts.transformed_matrix)
    result_df = _build_result_df(prepared_df, labels, "agglomerative", embeddings)
    cluster_summary = _sorted_cluster_summary(result_df)

    disease_columns = [
        column for column in feature_columns if column in feature_artifacts.binary_columns
    ]
    numeric_profile, categorical_profile, disease_profile = _build_profiles(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )
    cluster_characteristics, cluster_narratives = _build_cluster_characteristics(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )

    return SegmentationArtifacts(
        method_name="agglomerative",
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        result_df=result_df,
        cluster_summary=cluster_summary,
        numeric_profile=numeric_profile,
        categorical_profile=categorical_profile,
        disease_profile=disease_profile,
        cluster_characteristics=cluster_characteristics,
        cluster_narratives=cluster_narratives,
        silhouette=_safe_silhouette(feature_artifacts.transformed_matrix, labels),
        k_distance=None,
        embeddings=embeddings,
        agglomerative_children=getattr(model, "children_", None),
        agglomerative_distances=getattr(model, "distances_", None),
    )


def run_kmeans_segmentation(
    prepared_df: pd.DataFrame,
    feature_columns: Sequence[str],
    n_clusters: int = 8,
    tsne_perplexity: float | None = None,
    random_state: int = 42,
) -> SegmentationArtifacts:
    feature_artifacts = prepare_feature_matrix(prepared_df, feature_columns)
    embeddings = compute_embeddings(
        feature_artifacts.transformed_matrix,
        tsne_perplexity=tsne_perplexity,
    )

    model = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=random_state,
    )
    labels = model.fit_predict(feature_artifacts.transformed_matrix)
    result_df = _build_result_df(prepared_df, labels, "kmeans", embeddings)
    cluster_summary = _sorted_cluster_summary(result_df)

    disease_columns = [
        column for column in feature_columns if column in feature_artifacts.binary_columns
    ]
    numeric_profile, categorical_profile, disease_profile = _build_profiles(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )
    cluster_characteristics, cluster_narratives = _build_cluster_characteristics(
        result_df,
        feature_artifacts.numeric_columns,
        feature_artifacts.categorical_columns,
        disease_columns,
    )

    return SegmentationArtifacts(
        method_name="kmeans",
        prepared_df=prepared_df,
        feature_columns=list(feature_columns),
        result_df=result_df,
        cluster_summary=cluster_summary,
        numeric_profile=numeric_profile,
        categorical_profile=categorical_profile,
        disease_profile=disease_profile,
        cluster_characteristics=cluster_characteristics,
        cluster_narratives=cluster_narratives,
        silhouette=_safe_silhouette(feature_artifacts.transformed_matrix, labels),
        k_distance=None,
        embeddings=embeddings,
    )


def build_embedding_dataframe(
    prepared_df: pd.DataFrame,
    feature_columns: Sequence[str],
    tsne_perplexity: float | None = None,
) -> tuple[pd.DataFrame, EmbeddingArtifacts]:
    feature_artifacts = prepare_feature_matrix(prepared_df, feature_columns)
    embeddings = compute_embeddings(
        feature_artifacts.transformed_matrix,
        tsne_perplexity=tsne_perplexity,
    )

    embedding_df = prepared_df.copy()
    embedding_df[PCA_1_COLUMN] = embeddings.pca_coordinates[:, 0]
    embedding_df[PCA_2_COLUMN] = embeddings.pca_coordinates[:, 1]
    embedding_df[TSNE_1_COLUMN] = embeddings.tsne_coordinates[:, 0]
    embedding_df[TSNE_2_COLUMN] = embeddings.tsne_coordinates[:, 1]
    return embedding_df, embeddings


def cluster_overview(cluster_summary: pd.DataFrame) -> dict[str, float | int]:
    non_noise_clusters = cluster_summary.loc[
        ~cluster_summary["is_noise"],
        CLUSTER_COLUMN,
    ].nunique()
    noise_count = int(
        cluster_summary.loc[cluster_summary["is_noise"], "patient_count"].sum()
        if cluster_summary["is_noise"].any()
        else 0
    )
    total_rows = int(cluster_summary["patient_count"].sum())
    noise_share = round((noise_count / total_rows) * 100, 2) if total_rows else 0.0

    return {
        "cluster_count": int(non_noise_clusters),
        "noise_count": noise_count,
        "total_rows": total_rows,
        "noise_share_pct": noise_share,
    }

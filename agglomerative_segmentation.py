from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from segmentation_utils import (
    CLUSTER_COLUMN,
    PCA_1_COLUMN,
    PCA_2_COLUMN,
    TSNE_1_COLUMN,
    TSNE_2_COLUMN,
    cluster_overview,
    get_default_feature_columns,
    load_dataset,
    prepare_patient_dataset,
    run_agglomerative_segmentation,
)


DEFAULT_INPUT_CSV = Path("data/crm_merged.csv")
DEFAULT_OUTPUT_CSV = Path("data/crm_agglomerative_segmented.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/agglomerative")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run agglomerative segmentation on the merged CRM dataset."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument(
        "--linkage",
        choices=("ward", "complete", "average", "single"),
        default="average",
    )
    parser.add_argument(
        "--metric",
        choices=("euclidean", "manhattan", "cosine"),
        default="cosine",
    )
    parser.add_argument("--reference-date", default=None)
    parser.add_argument("--keep-duplicate-rows", action="store_true")
    parser.add_argument("--tsne-perplexity", type=float, default=None)
    parser.add_argument("--features", nargs="*", default=None)
    return parser.parse_args()


def _color_lookup(cluster_labels: list[int]):
    cluster_only = [label for label in cluster_labels if label != -1]
    color_map = matplotlib.colormaps.get_cmap("tab20")
    return {
        label: color_map(index / max(1, len(cluster_only)))
        for index, label in enumerate(cluster_only)
    }


def save_embedding_scatter_plot(segmented_df, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    cluster_labels = sorted(segmented_df[CLUSTER_COLUMN].unique().tolist())
    color_lookup = _color_lookup(cluster_labels)

    for label in cluster_labels:
        subset = segmented_df[segmented_df[CLUSTER_COLUMN] == label]
        ax.scatter(
            subset[x_col],
            subset[y_col],
            s=35,
            alpha=0.75,
            label=f"cluster {label}",
            color=color_lookup[label],
            edgecolors="none",
        )

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_cluster_size_plot(cluster_summary, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(cluster_summary["cluster_label"], cluster_summary["patient_count"], color="#d97706")
    ax.set_title("Cluster sizes")
    ax.set_xlabel("Cluster label")
    ax.set_ylabel("Patient count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    raw_df = load_dataset(str(args.input_csv))
    prepared_df = prepare_patient_dataset(
        raw_df,
        aggregate_patients=not args.keep_duplicate_rows,
        reference_date=args.reference_date,
    )
    feature_columns = args.features or get_default_feature_columns(prepared_df)

    artifacts = run_agglomerative_segmentation(
        prepared_df=prepared_df,
        feature_columns=feature_columns,
        n_clusters=args.n_clusters,
        linkage=args.linkage,
        metric=args.metric,
        tsne_perplexity=args.tsne_perplexity,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    artifacts.result_df.to_csv(args.output_csv, index=False)
    artifacts.cluster_summary.to_csv(args.output_dir / "cluster_summary.csv", index=False)
    if not artifacts.numeric_profile.empty:
        artifacts.numeric_profile.to_csv(args.output_dir / "numeric_profile.csv", index=False)
    if not artifacts.categorical_profile.empty:
        artifacts.categorical_profile.to_csv(args.output_dir / "categorical_profile.csv", index=False)
    if not artifacts.disease_profile.empty:
        artifacts.disease_profile.to_csv(args.output_dir / "disease_profile.csv")
    if not artifacts.cluster_characteristics.empty:
        artifacts.cluster_characteristics.to_csv(args.output_dir / "cluster_characteristics.csv", index=False)
    if not artifacts.cluster_narratives.empty:
        artifacts.cluster_narratives.to_csv(args.output_dir / "cluster_narratives.csv", index=False)

    save_embedding_scatter_plot(
        artifacts.result_df,
        PCA_1_COLUMN,
        PCA_2_COLUMN,
        "Agglomerative clusters projected onto PCA",
        args.output_dir / "cluster_scatter_pca.png",
    )
    save_embedding_scatter_plot(
        artifacts.result_df,
        TSNE_1_COLUMN,
        TSNE_2_COLUMN,
        "Agglomerative clusters projected onto t-SNE",
        args.output_dir / "cluster_scatter_tsne.png",
    )
    save_cluster_size_plot(artifacts.cluster_summary, args.output_dir / "cluster_sizes.png")

    overview = cluster_overview(artifacts.cluster_summary)
    print(f"input_csv={args.input_csv}")
    print(f"output_csv={args.output_csv}")
    print(f"output_dir={args.output_dir}")
    print(f"rows_clustered={overview['total_rows']}")
    print(f"clusters_found={overview['cluster_count']}")
    print(f"noise_points={overview['noise_count']}")
    print(f"noise_share_pct={overview['noise_share_pct']}")
    print(f"silhouette={artifacts.silhouette}")
    print("features_used=" + ", ".join(feature_columns))


if __name__ == "__main__":
    main()

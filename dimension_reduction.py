from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from segmentation_utils import (
    PCA_1_COLUMN,
    PCA_2_COLUMN,
    TSNE_1_COLUMN,
    TSNE_2_COLUMN,
    build_embedding_dataframe,
    get_default_feature_columns,
    load_dataset,
    prepare_patient_dataset,
)


DEFAULT_INPUT_CSV = Path("data/crm_merged.csv")
DEFAULT_OUTPUT_CSV = Path("data/crm_embeddings.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/dimension_reduction")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PCA and t-SNE embeddings for the merged CRM dataset."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-date", default=None)
    parser.add_argument("--keep-duplicate-rows", action="store_true")
    parser.add_argument("--tsne-perplexity", type=float, default=None)
    parser.add_argument("--features", nargs="*", default=None)
    return parser.parse_args()


def save_scatter_plot(dataframe, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(dataframe[x_col], dataframe[y_col], s=18, alpha=0.6, color="#2563eb", edgecolors="none")
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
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

    embedding_df, embeddings = build_embedding_dataframe(
        prepared_df=prepared_df,
        feature_columns=feature_columns,
        tsne_perplexity=args.tsne_perplexity,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    embedding_df.to_csv(args.output_csv, index=False)
    save_scatter_plot(
        embedding_df,
        PCA_1_COLUMN,
        PCA_2_COLUMN,
        "PCA projection of CRM patients",
        args.output_dir / "pca_scatter.png",
    )
    save_scatter_plot(
        embedding_df,
        TSNE_1_COLUMN,
        TSNE_2_COLUMN,
        "t-SNE projection of CRM patients",
        args.output_dir / "tsne_scatter.png",
    )

    explained = embeddings.pca_explained_variance_ratio
    print(f"input_csv={args.input_csv}")
    print(f"output_csv={args.output_csv}")
    print(f"output_dir={args.output_dir}")
    print(f"rows_embedded={len(embedding_df)}")
    print(f"pca_explained_variance_ratio={explained.tolist()}")
    print("features_used=" + ", ".join(feature_columns))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


DEFAULT_DEMOGRAPHIC_CSV = Path("data/crm_demographic.csv")
DEFAULT_DISEASE_CSV = Path("data/crm_disease.csv")
DEFAULT_OUTPUT_CSV = Path("data/crm_merged.csv")
NHS_NUMBER_COLUMN = "NHS number"
OUTPUT_COLUMNS_TO_DROP = {"Patient ID", "Patient Count"}


def standardize_nhs_column(dataframe: pd.DataFrame) -> pd.DataFrame:
    renamed_columns: dict[str, str] = {}

    for column in dataframe.columns:
        stripped = column.strip().lstrip("\ufeff")
        if stripped == NHS_NUMBER_COLUMN:
            renamed_columns[column] = NHS_NUMBER_COLUMN

    return dataframe.rename(columns=renamed_columns)


def clean_disease_column_name(column_name: str) -> str:
    cleaned = column_name.strip().lstrip("\ufeff")
    cleaned = re.sub(r":\s*Patient ID\s*$", "", cleaned, flags=re.IGNORECASE)

    if "|" in cleaned:
        cleaned = cleaned.split("|")[-1].strip()

    cleaned = re.sub(
        r"^[A-Z]{2,}[A-Z0-9]*\d[A-Z0-9]*(?:\s*-\s*R[\w]+)?\s*-\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(r"^Register\s*-\s*", "", cleaned, flags=re.IGNORECASE)

    return cleaned.strip()


def normalize_output_column_name(column_name: str) -> str:
    normalized = column_name.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_")


def build_disease_flags(disease_df: pd.DataFrame) -> pd.DataFrame:
    disease_df = standardize_nhs_column(disease_df).copy()
    ignored_columns = {NHS_NUMBER_COLUMN, "Patient Count"}
    raw_disease_columns = [
        column for column in disease_df.columns if column not in ignored_columns
    ]

    renamed_columns = {
        column: clean_disease_column_name(column) for column in raw_disease_columns
    }
    disease_flags = disease_df[[NHS_NUMBER_COLUMN] + raw_disease_columns].rename(
        columns=renamed_columns
    )

    cleaned_disease_columns = [
        column for column in disease_flags.columns if column != NHS_NUMBER_COLUMN
    ]
    for column in cleaned_disease_columns:
        values = disease_flags[column].fillna("").astype("string").str.strip()
        disease_flags[column] = (values != "").astype("int64")

    return disease_flags


def merge_dataframes(
    demographic_df: pd.DataFrame,
    disease_df: pd.DataFrame,
) -> pd.DataFrame:
    demographic_df = standardize_nhs_column(demographic_df.copy())
    disease_flags = build_disease_flags(disease_df.copy())

    merged_df = demographic_df.merge(disease_flags, on=NHS_NUMBER_COLUMN, how="outer")

    disease_columns = [column for column in disease_flags.columns if column != NHS_NUMBER_COLUMN]
    merged_df[disease_columns] = merged_df[disease_columns].fillna(0).astype("int64")
    merged_df = merged_df.drop(
        columns=[column for column in OUTPUT_COLUMNS_TO_DROP if column in merged_df.columns]
    )
    merged_df = merged_df.rename(
        columns={column: normalize_output_column_name(column) for column in merged_df.columns}
    )
    return merged_df


def merge_datasets(
    demographic_csv: Path,
    disease_csv: Path,
    output_csv: Path,
) -> None:
    demographic_df = pd.read_csv(demographic_csv, encoding="utf-8-sig", dtype="string")
    disease_df = pd.read_csv(disease_csv, encoding="utf-8-sig", dtype="string")
    merged_df = merge_dataframes(demographic_df, disease_df)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge CRM demographic and disease register CSVs on NHS number."
    )
    parser.add_argument(
        "--demographic-csv",
        type=Path,
        default=DEFAULT_DEMOGRAPHIC_CSV,
        help=f"Path to the demographic CSV. Default: {DEFAULT_DEMOGRAPHIC_CSV}",
    )
    parser.add_argument(
        "--disease-csv",
        type=Path,
        default=DEFAULT_DISEASE_CSV,
        help=f"Path to the disease-register CSV. Default: {DEFAULT_DISEASE_CSV}",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Path for the merged CSV. Default: {DEFAULT_OUTPUT_CSV}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_datasets(args.demographic_csv, args.disease_csv, args.output_csv)


if __name__ == "__main__":
    main()

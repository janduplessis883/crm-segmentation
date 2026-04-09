from __future__ import annotations

import argparse
from pathlib import Path

from segmentation_utils import aggregate_patient_level, load_dataset, sanitize_for_app


DEFAULT_INPUT_CSV = Path("data/crm_merged.csv")
DEFAULT_OUTPUT_CSV = Path("data/crm_sample_app_data.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an anonymised patient-level sample dataset for the Streamlit app."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_df = load_dataset(str(args.input_csv))
    patient_df = aggregate_patient_level(raw_df)
    sample_df = sanitize_for_app(patient_df)
    sample_df = sample_df.reset_index(drop=True)
    sample_df["nhs_number"] = range(1, len(sample_df) + 1)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(args.output_csv, index=False)

    print(f"input_csv={args.input_csv}")
    print(f"output_csv={args.output_csv}")
    print(f"rows={len(sample_df)}")


if __name__ == "__main__":
    main()

# CRM Patient Segmentation

This project merges CRM demographic and disease-register CSV files, prepares a patient-level dataset, and explores segmentation using clustering and dimensionality reduction.

## Files

- [merge_crm_datasets.py](/Users/janduplessis/code/janduplessis883/crm-segment/merge_crm_datasets.py)
  Merges the demographic and disease CSVs on `NHS number`, converts disease-register membership to `0/1`, removes `patient_id` and `patient_count`, and normalizes column names.
- [dbscan_segmentation.py](/Users/janduplessis/code/janduplessis883/crm-segment/dbscan_segmentation.py)
  Runs DBSCAN clustering and saves segmented data plus plots.
- [agglomerative_segmentation.py](/Users/janduplessis/code/janduplessis883/crm-segment/agglomerative_segmentation.py)
  Runs agglomerative clustering and saves segmented data plus plots.
- [dimension_reduction.py](/Users/janduplessis/code/janduplessis883/crm-segment/dimension_reduction.py)
  Generates PCA and t-SNE embeddings without clustering.
- [streamlit_app.py](/Users/janduplessis/code/janduplessis883/crm-segment/streamlit_app.py)
  Interactive app for exploring clustering outputs and embeddings.

## Input data

Place the source files in [data](/Users/janduplessis/code/janduplessis883/crm-segment/data):

- `crm_demographic.csv`
- `crm_disease.csv`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r /Users/janduplessis/code/janduplessis883/crm-segment/requirements.txt
```

## 1. Merge the source datasets

```bash
python3 /Users/janduplessis/code/janduplessis883/crm-segment/merge_crm_datasets.py
```

This creates:

- [crm_merged.csv](/Users/janduplessis/code/janduplessis883/crm-segment/data/crm_merged.csv)

## 2. Run DBSCAN segmentation

```bash
python3 /Users/janduplessis/code/janduplessis883/crm-segment/dbscan_segmentation.py --reference-date 2026-04-09 --tsne-perplexity 30
```

This creates:

- [crm_dbscan_segmented.csv](/Users/janduplessis/code/janduplessis883/crm-segment/data/crm_dbscan_segmented.csv)
- [outputs/dbscan](/Users/janduplessis/code/janduplessis883/crm-segment/outputs/dbscan)

Key outputs include cluster summaries, cluster profiles, PCA cluster plots, t-SNE cluster plots, and the DBSCAN k-distance plot.

## 3. Run agglomerative segmentation

```bash
python3 /Users/janduplessis/code/janduplessis883/crm-segment/agglomerative_segmentation.py --reference-date 2026-04-09 --tsne-perplexity 30
```

This creates:

- [crm_agglomerative_segmented.csv](/Users/janduplessis/code/janduplessis883/crm-segment/data/crm_agglomerative_segmented.csv)
- [outputs/agglomerative](/Users/janduplessis/code/janduplessis883/crm-segment/outputs/agglomerative)

Agglomerative clustering is included as a second segmentation method because it provides fixed, interpretable groups and complements DBSCAN’s density-based approach.

## 4. Generate PCA and t-SNE embeddings only

```bash
python3 /Users/janduplessis/code/janduplessis883/crm-segment/dimension_reduction.py --reference-date 2026-04-09 --tsne-perplexity 30
```

This creates:

- [crm_embeddings.csv](/Users/janduplessis/code/janduplessis883/crm-segment/data/crm_embeddings.csv)
- [outputs/dimension_reduction](/Users/janduplessis/code/janduplessis883/crm-segment/outputs/dimension_reduction)

## 5. Launch the interactive app

```bash
streamlit run /Users/janduplessis/code/janduplessis883/crm-segment/streamlit_app.py
```

The app lets you:

- choose feature columns
- switch between DBSCAN and agglomerative clustering
- use K-means with a Yellowbrick elbow plot
- tune clustering parameters
- inspect PCA and t-SNE views
- compare cluster sizes and disease prevalence
- download segmented datasets and embeddings

## Notes

- The clustering scripts default to collapsing the merged data to one row per `nhs_number` before modelling.
- `age_years` is derived from `date_of_birth`.
- Direct identifiers such as name, email, and telephone number are excluded from clustering features by default.
- DBSCAN can mark patients as noise (`segment_label = -1`), while agglomerative clustering assigns every patient to a cluster.

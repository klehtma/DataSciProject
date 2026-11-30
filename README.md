# Improving Trajectory Data in Mobile Networks

**Authors:** Karl Erik Lehtma, Mairold Kurg, Mathias Mander  
**Group:** D6  
**Course:** LTAT.02.002 – Introduction to Data Science  
**Semester:** Autumn 2026

## Goal

Mobile network operators collect huge volumes of 5G/4G signalling logs, including session setup, handover, and mobility-management messages. However, these logs do not come with ready-made labels indicating which device logs behave anomalously.

Our goal is to develop a classifier that identifies anomalous logs using only network-layer attributes, such as interface type, serving node, message name, and APN.

## Repository Contents

- **`example1.csv`** – Raw, per-device signalling data export, with one row per message. This is the initial input for the pipeline.

- **`data_cleaning_refactored.ipynb`** – The data-preparation and labeling notebook. It documents the meaning of each feature, checks for and reports missing values, and computes geometric features from each cell's coverage sector. These features include:
  - Distance between consecutive points
  - Time difference between consecutive points
  - Margin of error
  - Speed
  - Whether two consecutive sectors overlap

  Sector overlap is determined using the `overlap()` function, which implements edge-edge, edge-arc, and arc-arc intersection tests. The geometry is projected into the **EPSG:5514** coordinate reference system. The mathematical explanation of the overlap function is provided in `overlap_osaline_selgitus.pdf`.

  Consecutive overlapping points are grouped into `streak_group`s, with each group then collapsed into a single representative record.

  The `spot_anomalies` algorithm evaluates all pairs of groups, not only adjacent ones, to identify the best-supported, physically plausible movement chain for each device. Groups that are not part of this chain are flagged as anomalous.

  The resulting flags are expanded back into row-level `is_anomaly` labels. Remaining missing categorical values are filled, and the labeled per-device CSV files are merged into a single file named **`final_result.csv`**, which serves as the input for the modeling notebook.

- **`model.ipynb`** – The complete modeling notebook. It includes a baseline model, Random Forest, CatBoost, and XGBoost pipelines. Hyperparameter tuning is performed using `RandomizedSearchCV` combined with `StratifiedKFold`, followed by model evaluation and comparison.

## How to Reproduce

1. Install the dependencies required by the notebooks.
2. Place the folder containing the per-device CSV files (one CSV file per device) in the same directory as the notebooks.
3. Run **`data_cleaning_refactored.ipynb`** from top to bottom to generate the labeled dataset, `final_result.csv`.
4. Run **`model.ipynb`** from top to bottom to reproduce the baseline model and all three tuned classifiers using `final_result.csv`.

# Improving Trajectory Data in Mobile Networks

**Authors:** Karl Erik Lehtma, Mairold Kurg, Mathias Mander  
**Group:** D6  
**Course:** LTAT.02.002 – Introduction to Data Science  
**Semester:** Autumn 2026

## Goal

Mobile network operators collect huge volumes of 5G/4G signalling logs, including session setup, handover, and mobility-management messages. However, these logs do not come with ready-made labels indicating which device logs behave anomalously.

Our goal is to develop a classifier that identifies anomalous logs using only network-layer attributes, such as interface type, serving node, message name, and APN.

## Repository Contents

- **`big_data.zip`** - All the labeled data, ready to fed into supervised learning model.
  - **`reachu_anomaly_batch.py`** - A second rule-based anomaly detection and labeling algorithm. It sorts records chronologically within each session and groups consecutive records with identical cell coverage geometries into `geometry_run_id` groups.
  
  The algorithm identifies two types of coverage regions (CIRCLE and ARC) and reconstructs their geometrical boundaries using coordinates, radii, and sector angles. The following information is calculated or evaluated:
    - Minimum distance between coverage regions
    - Overlap area between coverage regions
    - Time difference between observations
    - Maximum physically plausible movement distance
    - Consistency of surrounding observations
  
  The `detect_anomalies()` function evaluates eight predefined trajectory patterns (P1–P8) including unrealistic jumps, isolated suspicious records and temporary deviations involving multiple network cells. Repeated switching between cells is used as additional contextual information.
  
  An additional review mechanism examines surrounding records to assess whether the detected inconsistencies originate from suspicious observations or unreliable reference points.
  
  The script automatically processes all CSV files in a specified folder and adds a row-level Boolean `is_anomaly_2` column while preserving the original data. The resulting anomaly candidate labels are used for subsequent supervised learning.

- **`data_cleaning_updated.ipynb`** – The data-preparation and labeling notebook. It documents the meaning of each feature, checks for and reports missing values, and computes geometric features from each cell's coverage sector. These features include:
  - Distance between consecutive points
  - Time difference between consecutive points
  - Margin of error
  - Speed
  - Whether two consecutive sectors overlap

  Sector overlap is determined using the `overlap()` function, which implements edge-edge, edge-arc, and arc-arc intersection tests. The geometry is projected into the **EPSG:5514** coordinate reference system. The mathematical explanation of the overlap function is provided in `overlap_osaline_selgitus.pdf`.

  Consecutive overlapping points are grouped into `streak_group`s, with each group then collapsed into a single representative record.

  The `spot_anomalies` algorithm evaluates all pairs of groups, not only adjacent ones, to identify the best-supported, physically plausible movement chain for each device. Groups that are not part of this chain are flagged as anomalous.

  The resulting flags are expanded back into row-level `is_anomaly` labels. Remaining missing categorical values are filled.

- **`model.ipynb`** – The complete modeling notebook. It includes Random Forest, CatBoost, LightGBM and XGBoost pipelines. The data is taken from the csv file and extra features are made if `add = True`. It uses TfidfVectorizer to create a numeric matrix based on weights from how often a term appears in the dataset. This was used to replace text values, so the models could still learn based on those features. The final model is a blend of all the other models. After the models have predicted the anomalies it creates a graph, which shows every models recall, precision and balanced accuracy.

## How to Reproduce

1. Install dataset (big_data.zip)
2. Run model.ipynb

**`data_cleaning_updated.ipynb`** and **`reachu_anomaly_batch.py`** files were used to run alogrithm1 and algorithm2 to label the data, so that we can train supervised learning models using only network attributes.

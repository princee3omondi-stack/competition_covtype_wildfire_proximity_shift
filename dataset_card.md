## Overview
This competition uses the U.S. Forest Service Covertype dataset (via scikit-learn) and reframes it as binary wildfire-proximate risk prediction (`target_wildfire_risk`).

The benchmark is designed around operationally hard terrain regimes: high elevation, near-fire-point zones, and ecological context shifts.

## Source
- Forest Covertype dataset (UCI / US Forest Service), accessed via scikit-learn:
  - https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html
- Original UCI reference:
  - https://archive.ics.uci.edu/ml/datasets/covertype

## License
Public-Domain-US-Gov

## Features
- Identifier:
  - `row_id`
- Core predictors:
  - terrain geometry, hydrology and road/fire distances, hillshade channels,
  - wilderness one-hot indicators,
  - soil-type one-hot indicators.
- Engineered predictors:
  - `hydro_vertical_abs`, `road_fire_gap`, `terrain_shade_range`, `elev_slope_interaction`, `fire_road_ratio`
- Target in train/solution:
  - `target_wildfire_risk` in `{0,1}`

## Target construction and limitation
- This benchmark does **not** contain direct wildfire-incident labels.
- `target_wildfire_risk` is a deterministic proxy derived from Covertype labels and terrain constraints:
  - `fire_prone_cover = 1` if `Cover_Type ∈ {1,2,5}`.
  - `near_fire = 1` if `Horizontal_Distance_To_Fire_Points` is in the bottom 20% (global quantile).
  - `steep = 1` if `Slope` is in the top 30% (global quantile).
  - `high_elev = 1` if `Elevation` is in the top 28% (global quantile).
  - `target_wildfire_risk = 1` iff `fire_prone_cover == 1` and (`near_fire == 1` or (`steep == 1` and `high_elev == 1`)).
- Interpretation:
  - Scores should be interpreted as **wildfire-proximate terrain risk proxy probabilities**, not historical fire ignition probabilities.
  - The `{1,2,5}` mapping is a benchmark design choice to form a coherent mountainous-conifer terrain-risk subset in this dataset; it should not be interpreted as a universal ecological ignition rule.

## Splitting & Leakage
- Split policy:
  - deterministic spatial-block + regime split:
    - spatial blocks are defined from binned `Elevation`, `Horizontal_Distance_To_Hydrology`, and `Aspect`;
    - blocks with `block_id % 5 == 0` are routed to test;
    - plus regime stress rows (high elevation, near fire points, wilderness holdout) are overrepresented in test.
- Hidden scoring slices in `solution.csv`:
  - `slice_high_elevation`
  - `slice_near_fire_points`
- Leakage risks:
  - random splits dilute terrain-regime challenge;
  - global preprocessing leaks test-distribution structure;
  - tuning for AUC alone ignores calibration failures in high-risk slices.
- Mitigations:
  - fold-safe preprocessing,
  - regime-aware validation,
  - composite metric with stress-slice penalties.
  - documented deterministic slice fallback in scorer for low-support hidden slices.

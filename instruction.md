## Objective
Predict the probability of binary wildfire-proximate risk (`target_wildfire_risk = 1`) from cartographic variables under terrain-regime and ecological-context shift.

This is a **Tabular Prediction (binary classification)** task focused on risk calibration in high-elevation and near-fire-point terrain slices.

Target construction (deterministic proxy):
- Let `cover_type` be the original Covertype class label in `{1..7}`.
- Define `fire_prone_cover = 1` when `cover_type ∈ {1,2,5}`, else `0`.
- Define:
  - `near_fire = 1` if `Horizontal_Distance_To_Fire_Points` is in the bottom 20% (global quantile)
  - `steep = 1` if `Slope` is in the top 30% (global quantile)
  - `high_elev = 1` if `Elevation` is in the top 28% (global quantile)
- Then:
  - `target_wildfire_risk = 1` iff `fire_prone_cover == 1` and (`near_fire == 1` or (`steep == 1` and `high_elev == 1`)).

Important scope note:
- This target is a **terrain-risk proxy** for wildfire-prone conditions, not a direct observed wildfire-occurrence label.
- Class subset `{1,2,5}` is chosen as a benchmark proxy because these classes, within this dataset, concentrate in mountainous conifer-associated regimes where slope/elevation/fire-distance interactions are strong. It is a modeling stress design, not an ecological claim of ignition causality.

## Inputs
- `train.csv`
  - Contains:
    - `row_id`
    - original Covertype cartographic features (terrain, hydrology, hillshade, wilderness, soil)
    - engineered risk features (`hydro_vertical_abs`, `road_fire_gap`, `terrain_shade_range`, `elev_slope_interaction`, `fire_road_ratio`)
    - target: `target_wildfire_risk`
- `test.csv`
  - Same feature schema as train, without target.

## Output
Create `submission.csv` with one row per `row_id` in test.

## Submission format
`submission.csv` must contain exactly:
1. `row_id`
2. `wildfire_risk_prob` (probability in `[0,1]`)

## Metric + constraints
Official deterministic metric (**lower is better**):

`0.50*LogLoss_all + 0.20*LogLoss_high_elevation + 0.20*LogLoss_near_fire + 0.10*(1-AUC_all)`

Where:
- `LogLoss_all`: binary log loss over all test rows
- `LogLoss_high_elevation`: log loss on hidden high-elevation slice
- `LogLoss_near_fire`: log loss on hidden near-fire-point slice
- `AUC_all`: ROC-AUC over all test rows
- Hidden slice columns in `solution.csv` are:
  - `slice_high_elevation`
  - `slice_near_fire_points`
- If a hidden slice has too few rows or only one class, scorer deterministically falls back to `LogLoss_all` for that slice term.

Run scoring:

`python3 score_submission.py --submission-path submission.csv --solution-path solution.csv`

Scorer checks:
- columns must match `sample_submission.csv` exactly
- row count and IDs must match test/solution exactly
- probabilities must be finite and in `[0,1]`

Validation guidance:
- avoid random row-level splits; use regime-aware validation
- evaluate both global fit and stress-slice calibration
- monitor high-risk underprediction separately from average error

## Data sanity checks
- Validate binary target prevalence overall and by elevation/fire-distance bins.
- Confirm deterministic train/test split regime composition (high elevation, near-fire, wilderness holdout).
- Inspect engineered risk features for outliers and physical plausibility.
- Check class balance drift across wilderness and soil blocks.

Rationale and dataset nuance:
- Terrain risk behavior is regime-dependent; global summaries can hide stress-slice failures.

## Validation strategy
- Use blocked or stratified regime-aware folds, not only random CV.
- Include explicit stress validation on:
  - high-elevation rows,
  - near-fire-distance rows,
  - combined high-elev + near-fire subset.
- Track `LogLoss_all`, `LogLoss_high_elevation`, `LogLoss_near_fire`, and AUC each run.
- Recommended deterministic fold recipe:
  - Build 4 folds using deterministic spatial blocks:
    - define `block_id` from binned `Elevation`, `Horizontal_Distance_To_Hydrology`, and `Aspect`,
    - Fold A valid: `block_id % 5 == 0`
    - Fold B valid: `block_id % 5 == 1`
    - Fold C valid: `block_id % 5 == 2`
    - Fold D valid: `block_id % 5 == 3`
  - Keep `block_id % 5 == 4` as local pseudo-holdout for final blend checks.
  - Inside each fold, report stress-slice metrics on high elevation and near-fire subsets.

Rationale and dataset nuance:
- Models that optimize average risk often underperform on sparse high-risk terrain slices.

## Preprocessing plan
- Fit preprocessing within each fold only.
- Keep one-hot blocks (`Wilderness_Area_*`, `Soil_Type_*`) intact.
- Standardize numeric features only where needed; preserve monotonic risk structure.
- Clip extreme engineered ratios conservatively after fold-safe diagnostics.

Rationale and dataset nuance:
- Over-smoothing sparse ecological indicators can erase signal in risk pockets.

## Baseline model
- Start with:
  - calibrated gradient-boosted trees,
  - regularized logistic regression for stable probability behavior.
- Blend probabilities and compare slice-level log-loss impacts.
- Add cost-sensitive weighting for high-risk terrain rows.
- Reproducible baseline configuration:
  - LightGBM:
    - `objective='binary'`, `n_estimators=800`, `learning_rate=0.03`,
    - `num_leaves=63`, `min_child_samples=120`, `subsample=0.85`,
    - `colsample_bytree=0.85`, `reg_alpha=0.05`, `reg_lambda=1.0`.
  - Logistic regression:
    - one-hot wilderness/soil retained, standardized numeric block,
    - `C=0.5`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=2000`.
  - Sample-weighting:
    - `w = 1 + 2.0*I(near_fire_proxy) + 1.5*I(high_elev_proxy)` where proxies are fold-train quantiles.
  - Blend:
    - `p_final = 0.7 * p_lgbm + 0.3 * p_logreg`, then isotonic calibration on fold predictions.

Rationale and model-choice justification:
- Trees capture nonlinear terrain interactions.
- Linear baseline improves robustness and calibration sanity checks.

## Iteration plan
- Optimize official composite metric directly.
- Iteration order:
  1. improve `LogLoss_near_fire`,
  2. improve `LogLoss_high_elevation`,
  3. recover global AUC without overconfidence,
  4. recalibrate blend for stress slices.
- Keep per-slice reliability diagnostics (calibration curves, decile lift).

Rationale and dataset nuance:
- Risk scores are operationally consumed as probabilities, not only rankings.

## Error analysis
- Slice false negatives by elevation deciles, fire-distance bins, and wilderness type.
- Investigate overconfident low-risk predictions on near-fire terrain.
- Compare errors in steep slopes vs flat areas.

Rationale and dataset nuance:
- Wildfire-proximate misses in sparse terrain regimes are highest operational risk.

## Leaderboard safety
- Favor stable multi-slice models over single-split gains.
- Avoid tuning solely for AUC if log-loss slices degrade.
- Re-test calibration after each feature-engineering change.

Rationale and dataset nuance:
- Composite metric penalizes poor slice calibration even with strong ranking.

## Submission checks
- Ensure exact schema: `row_id`, `wildfire_risk_prob`.
- Ensure finite probabilities in `[0,1]`.
- Run:
  - `python3 score_submission.py --submission-path sample_submission.csv --solution-path solution.csv`
  - `python3 score_submission.py --submission-path perfect_submission.csv --solution-path solution.csv`

Rationale and dataset nuance:
- Deterministic checks prevent avoidable submission-format failures.

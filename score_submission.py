import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

ID_COL = "row_id"
TARGET_COL = "target_wildfire_risk"
PRED_COL = "wildfire_risk_prob"
SLICE_ELEV = "slice_high_elevation"
SLICE_FIRE = "slice_near_fire_points"


def _fail(msg: str) -> None:
    sys.stderr.write(str(msg).strip() + "\n")
    sys.exit(1)


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        _fail(f"{name} missing required columns: {missing}")


def _safe_logloss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return float(log_loss(y_true, y_prob, labels=[0, 1]))


def compute_score(submission_path: Path, solution_path: Path) -> float:
    if not submission_path.exists():
        _fail(f"Submission file not found: {submission_path}")
    if not solution_path.exists():
        _fail(f"Solution file not found: {solution_path}")

    sub = pd.read_csv(submission_path)
    sol = pd.read_csv(solution_path)

    _require_columns(sub, [ID_COL, PRED_COL], "submission")
    _require_columns(sol, [ID_COL, TARGET_COL, SLICE_ELEV, SLICE_FIRE], "solution")

    if len(sub) != len(sol):
        _fail("Submission row count must match solution row count.")
    if sub[ID_COL].duplicated().any():
        _fail("Submission contains duplicate row_id values.")
    if set(sub[ID_COL]) != set(sol[ID_COL]):
        _fail("Submission IDs must match solution IDs exactly.")

    p = sub[PRED_COL].to_numpy(dtype=float)
    if np.isnan(p).any() or np.isinf(p).any():
        _fail("Submission contains non-finite probabilities.")
    if ((p < 0) | (p > 1)).any():
        _fail("Probabilities must be in [0,1].")

    local_dir = solution_path.resolve().parent
    sample_path = local_dir / "sample_submission.csv"
    test_path = local_dir / "test.csv"

    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        if list(sub.columns) != list(sample.columns):
            _fail(f"Submission columns must match sample_submission.csv exactly: {list(sample.columns)}")

    if test_path.exists():
        test = pd.read_csv(test_path)
        if len(sub) != len(test):
            _fail("Submission row count must equal test.csv rows.")
        if set(sub[ID_COL]) != set(test[ID_COL]):
            _fail("Submission IDs must match test.csv IDs.")

    merged = sol.merge(sub[[ID_COL, PRED_COL]], on=ID_COL, how='left')
    if merged[PRED_COL].isna().any():
        _fail("Submission missing predictions for some IDs.")

    y = merged[TARGET_COL].astype(int).to_numpy()
    prob = np.clip(merged[PRED_COL].to_numpy(dtype=float), 1e-6, 1 - 1e-6)

    ll_all = _safe_logloss(y, prob)
    auc_all = roc_auc_score(y, prob)
    elev_mask = merged[SLICE_ELEV].astype(int).to_numpy() == 1
    fire_mask = merged[SLICE_FIRE].astype(int).to_numpy() == 1

    ll_elev = ll_all
    ll_fire = ll_all
    if elev_mask.sum() >= 100 and np.unique(y[elev_mask]).size == 2:
        ll_elev = _safe_logloss(y[elev_mask], prob[elev_mask])
    if fire_mask.sum() >= 100 and np.unique(y[fire_mask]).size == 2:
        ll_fire = _safe_logloss(y[fire_mask], prob[fire_mask])

    # Lower is better
    score = 0.50 * ll_all + 0.20 * ll_elev + 0.20 * ll_fire + 0.10 * (1.0 - auc_all)
    return float(score)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission-path', type=Path, required=True)
    parser.add_argument('--solution-path', type=Path, required=True)
    args = parser.parse_args()
    print(f"{compute_score(args.submission_path, args.solution_path):.10f}")


if __name__ == '__main__':
    main()

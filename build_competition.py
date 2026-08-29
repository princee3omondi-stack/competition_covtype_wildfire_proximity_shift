"""Deterministically rebuild competition_covtype_wildfire_proximity_shift assets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype


def build(out: Path) -> None:
    out.mkdir(exist_ok=True)

    X, y = fetch_covtype(return_X_y=True, as_frame=True)
    df = X.copy()
    df["row_id"] = np.arange(1, len(df) + 1)

    fire_prone_cover = pd.Series(y).isin([1, 2, 5]).astype(int)
    near_fire = (
        df["Horizontal_Distance_To_Fire_Points"]
        <= df["Horizontal_Distance_To_Fire_Points"].quantile(0.20)
    ).astype(int)
    steep = (df["Slope"] >= df["Slope"].quantile(0.70)).astype(int)
    high_elev = (df["Elevation"] >= df["Elevation"].quantile(0.72)).astype(int)
    df["target_wildfire_risk"] = (
        (fire_prone_cover == 1) & ((near_fire == 1) | ((steep == 1) & (high_elev == 1)))
    ).astype(int)

    df["hydro_vertical_abs"] = df["Vertical_Distance_To_Hydrology"].abs()
    df["road_fire_gap"] = (
        df["Horizontal_Distance_To_Roadways"] - df["Horizontal_Distance_To_Fire_Points"]
    ).astype(float)
    df["terrain_shade_range"] = (
        df["Hillshade_9am"] - df["Hillshade_3pm"]
    ).abs().astype(float)
    df["elev_slope_interaction"] = (df["Elevation"] * (1 + df["Slope"])).astype(float)
    df["fire_road_ratio"] = df["Horizontal_Distance_To_Fire_Points"] / np.maximum(
        df["Horizontal_Distance_To_Roadways"], 1
    )

    wilderness_cols = [c for c in df.columns if c.startswith("Wilderness_Area_")]
    wild_holdout_col = wilderness_cols[-1]

    # Deterministic spatial-block partition proxy using terrain bins.
    elev_bin = pd.qcut(df["Elevation"], q=10, labels=False, duplicates="drop").astype(int)
    hydro_bin = pd.qcut(
        df["Horizontal_Distance_To_Hydrology"], q=8, labels=False, duplicates="drop"
    ).astype(int)
    aspect_bin = pd.cut(
        df["Aspect"], bins=[-1, 45, 90, 135, 180, 225, 270, 315, 360], labels=False
    ).astype(int)
    spatial_block = elev_bin * 100 + hydro_bin * 10 + aspect_bin

    is_test = (
        (df["Elevation"] >= df["Elevation"].quantile(0.78))
        | (
            df["Horizontal_Distance_To_Fire_Points"]
            <= df["Horizontal_Distance_To_Fire_Points"].quantile(0.22)
        )
        | (df[wild_holdout_col] == 1)
        | ((spatial_block % 5) == 0)
    )

    train = df.loc[~is_test].copy()
    test = df.loc[is_test].copy()

    feature_cols = [c for c in df.columns if c != "target_wildfire_risk"]
    train_out = train[feature_cols + ["target_wildfire_risk"]].copy().sort_values("row_id")
    test_out = test[feature_cols].copy().sort_values("row_id")

    solution = test[["row_id", "target_wildfire_risk"]].copy().sort_values("row_id")
    solution["slice_high_elevation"] = (
        test["Elevation"] >= test["Elevation"].quantile(0.82)
    ).astype(int).values
    solution["slice_near_fire_points"] = (
        test["Horizontal_Distance_To_Fire_Points"]
        <= test["Horizontal_Distance_To_Fire_Points"].quantile(0.18)
    ).astype(int).values

    base_rate = float(train_out["target_wildfire_risk"].mean())
    sample = test_out[["row_id"]].copy()
    sample["wildfire_risk_prob"] = np.clip(base_rate, 1e-4, 1 - 1e-4)
    perfect = solution[["row_id"]].copy()
    perfect["wildfire_risk_prob"] = solution["target_wildfire_risk"].astype(float)

    train_out.to_csv(out / "train.csv", index=False)
    test_out.to_csv(out / "test.csv", index=False)
    solution.to_csv(out / "solution.csv", index=False)
    sample.to_csv(out / "sample_submission.csv", index=False)
    perfect.to_csv(out / "perfect_submission.csv", index=False)

    print(f"Rebuilt assets in: {out.resolve()}")
    print(
        "train",
        len(train_out),
        "test",
        len(test_out),
        "pos_rate_train",
        round(float(train_out.target_wildfire_risk.mean()), 4),
        "pos_rate_test",
        round(float(solution.target_wildfire_risk.mean()), 4),
    )


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)

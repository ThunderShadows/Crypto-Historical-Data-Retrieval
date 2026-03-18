"""
ml_model.py
===========
Machine Learning model for predicting future crypto price differences.

Objective
---------
Predict two regression targets:
  • %_Diff_From_High_Next_{v2}_Days  – how much higher the next-v2-day high
                                       will be relative to today's close
  • %_Diff_From_Low_Next_{v2}_Days   – how much lower the next-v2-day low
                                       will be relative to today's close

Features (inputs)
-----------------
  1. Days_Since_High_Last_{v1}_Days
  2. %_Diff_From_High_Last_{v1}_Days
  3. Days_Since_Low_Last_{v1}_Days
  4. %_Diff_From_Low_Last_{v1}_Days

Model
-----
  RandomForestRegressor wrapped in a MultiOutputRegressor so both targets
  are predicted simultaneously.  A GradientBoostingRegressor is also trained
  as a fallback/comparison; the better model (lower test RMSE) is kept.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_feature_target_names(variable1: int, variable2: int):
    """Return (feature_names, target_names) based on the window parameters."""
    features = [
        f"Days_Since_High_Last_{variable1}_Days",
        f"%_Diff_From_High_Last_{variable1}_Days",
        f"Days_Since_Low_Last_{variable1}_Days",
        f"%_Diff_From_Low_Last_{variable1}_Days",
    ]
    targets = [
        f"%_Diff_From_High_Next_{variable2}_Days",
        f"%_Diff_From_Low_Next_{variable2}_Days",
    ]
    return features, targets


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_model(
    df: pd.DataFrame,
    variable1: int = 7,
    variable2: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train a multi-output regression model on the metrics DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of calculate_metrics (must contain all feature/target columns).
    variable1 : int
        Look-back period used when the DataFrame was created (default 7).
    variable2 : int
        Look-forward period used when the DataFrame was created (default 5).
    test_size : float
        Fraction of data reserved for testing (default 0.2 = 20 %).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict with keys:
        "model"          – fitted sklearn estimator (best of RF vs GB)
        "scaler"         – fitted StandardScaler
        "feature_names"  – list of input column names
        "target_names"   – list of target column names
        "variable1"      – stored v1 for use in predict_outcomes
        "variable2"      – stored v2 for use in predict_outcomes
        "metrics"        – dict of evaluation metrics on the test set
    """
    feature_names, target_names = _build_feature_target_names(variable1, variable2)

    # Drop rows with NaN in any feature or target column
    cols_needed = feature_names + target_names
    clean_df = df[cols_needed].dropna()

    if len(clean_df) < 20:
        raise ValueError(
            f"Only {len(clean_df)} clean rows found – need at least 20 to train. "
            "Fetch more historical data or reduce test_size."
        )

    X = clean_df[feature_names].values
    y = clean_df[target_names].values

    # Train / test split (no shuffle to respect time-series ordering)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # --- Model 1: Random Forest -------------------------------------------
    rf = MultiOutputRegressor(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )
    )
    rf.fit(X_train_sc, y_train)
    rf_preds = rf.predict(X_test_sc)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))

    # --- Model 2: Gradient Boosting (one per target) ----------------------
    gb = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=random_state,
        )
    )
    gb.fit(X_train_sc, y_train)
    gb_preds = gb.predict(X_test_sc)
    gb_rmse = np.sqrt(mean_squared_error(y_test, gb_preds))

    # Pick the model with lower test RMSE
    if rf_rmse <= gb_rmse:
        best_model, best_preds, model_name = rf, rf_preds, "RandomForest"
    else:
        best_model, best_preds, model_name = gb, gb_preds, "GradientBoosting"

    # Evaluation metrics per target
    eval_metrics = {"model_selected": model_name}
    for j, tname in enumerate(target_names):
        rmse = np.sqrt(mean_squared_error(y_test[:, j], best_preds[:, j]))
        r2 = r2_score(y_test[:, j], best_preds[:, j])
        eval_metrics[f"RMSE_{tname}"] = round(rmse, 6)
        eval_metrics[f"R2_{tname}"] = round(r2, 6)

    eval_metrics["overall_RMSE"] = round(
        np.sqrt(mean_squared_error(y_test, best_preds)), 6
    )
    eval_metrics["train_samples"] = len(X_train)
    eval_metrics["test_samples"] = len(X_test)

    print("\n=== Model Training Results ===")
    for k, v in eval_metrics.items():
        print(f"  {k}: {v}")

    return {
        "model": best_model,
        "scaler": scaler,
        "feature_names": feature_names,
        "target_names": target_names,
        "variable1": variable1,
        "variable2": variable2,
        "metrics": eval_metrics,
    }


def predict_outcomes(
    model_bundle: dict,
    days_since_high: float,
    pct_diff_from_high: float,
    days_since_low: float,
    pct_diff_from_low: float,
) -> dict:
    """
    Predict future high/low percentage differences using a trained model bundle.

    Parameters
    ----------
    model_bundle : dict
        The dict returned by train_model.
    days_since_high : float
        Days_Since_High_Last_{v1}_Days for the current observation.
    pct_diff_from_high : float
        %_Diff_From_High_Last_{v1}_Days for the current observation (e.g. -1.5).
    days_since_low : float
        Days_Since_Low_Last_{v1}_Days for the current observation.
    pct_diff_from_low : float
        %_Diff_From_Low_Last_{v1}_Days for the current observation (e.g. 3.2).

    Returns
    -------
    dict
        {
          "%_Diff_From_High_Next_{v2}_Days": <predicted float>,
          "%_Diff_From_Low_Next_{v2}_Days":  <predicted float>,
        }
    """
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    target_names = model_bundle["target_names"]

    features = np.array([[
        days_since_high,
        pct_diff_from_high,
        days_since_low,
        pct_diff_from_low,
    ]])

    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    result = {tname: round(float(pred), 4) for tname, pred in zip(target_names, prediction)}

    print("\n=== Prediction ===")
    print(f"  Input  → days_since_high={days_since_high}, pct_diff_high={pct_diff_from_high}%,"
          f" days_since_low={days_since_low}, pct_diff_low={pct_diff_from_low}%")
    for k, v in result.items():
        print(f"  Output → {k}: {v}%")

    return result

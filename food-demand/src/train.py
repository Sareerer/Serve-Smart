"""
Train and evaluate meal demand forecasting models (Naik Alam).

Models aligned with the CS351 project proposal:
  - Non-AI Baselines:
      1. Naive (same meal last week: lag_same_meal_term)
      2. Moving Average (4-week slot mean: slot_mean_4w)
  - AI Models:
      1. Ridge Regression (interpretable linear baseline)
      2. Random Forest Regressor
      3. XGBoost Regressor
      4. SARIMA (classical time-series model per meal slot)

Outputs:
  - data/processed/predictions.csv        (test-set predictions for waste.py)
  - data/processed/future_predictions.csv (next-week forecast for dashboard)
  - data/processed/model_metrics.csv      (MAE, RMSE, MAPE comparison)
  - data/processed/feature_importance.csv (top features from best tree model)
  - models/best_model.joblib              (saved best model for Streamlit)
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# Allow importing features.py from src/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_COLS, TARGET


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error (%), avoiding division by zero."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def evaluate(y_true, y_pred):
    """Return MAE, RMSE, and MAPE."""
    y_pred = np.clip(y_pred, 0, None)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE": round(mape(y_true, y_pred), 2),
    }


def fit_predict_sarima(train_df, target_df):
    """Fit a simple weekly SARIMA(1,0,1)(1,1,1,7) per meal_slot and forecast target_df."""
    preds = pd.Series(index=target_df.index, dtype=float)
    for slot in target_df["meal_slot"].unique():
        tr_slot = train_df[train_df["meal_slot"] == slot].sort_values("date")
        te_slot = target_df[target_df["meal_slot"] == slot].sort_values("date")
        if len(te_slot) == 0:
            continue
        series = tr_slot[TARGET].astype(float).values
        try:
            model = SARIMAX(
                series,
                order=(1, 0, 1),
                seasonal_order=(1, 1, 1, 7),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False)
            fc = res.forecast(steps=len(te_slot))
            preds.loc[te_slot.index] = np.clip(fc, 0, None)
        except Exception:
            # Fallback to slot mean if SARIMA fails to converge
            preds.loc[te_slot.index] = float(np.mean(series))
    return preds.fillna(float(train_df[TARGET].mean())).values


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["date"])
    fut = pd.read_csv(os.path.join(data_dir, "future_features.csv"), parse_dates=["date"])

    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    X_tr, y_tr = tr[FEATURE_COLS], tr[TARGET]
    X_va, y_va = va[FEATURE_COLS], va[TARGET]
    X_te, y_te = te[FEATURE_COLS], te[TARGET]

    # Fill missing lag values (first ~81 rows of Sep 2023) using training medians
    medians = X_tr.median()
    X_tr_filled = X_tr.fillna(medians)
    X_va_filled = X_va.fillna(medians)
    X_te_filled = X_te.fillna(medians)
    X_fut_filled = fut[FEATURE_COLS].fillna(medians)

    results = []
    val_preds = {}
    test_preds = {}

    # 1. Non-AI Baselines
    naive_va = va["lag_same_meal_term"].fillna(va["slot_mean_prev_4weeks"]).values
    naive_te = te["lag_same_meal_term"].fillna(te["slot_mean_prev_4weeks"]).values
    results.append({"Model": "Baseline: Naive (Last Week)", "Split": "val", **evaluate(y_va, naive_va)})
    results.append({"Model": "Baseline: Naive (Last Week)", "Split": "test", **evaluate(y_te, naive_te)})

    ma_va = va["slot_mean_prev_4weeks"].fillna(y_tr.mean()).values
    ma_te = te["slot_mean_prev_4weeks"].fillna(y_tr.mean()).values
    results.append({"Model": "Baseline: Moving Avg (4w)", "Split": "val", **evaluate(y_va, ma_va)})
    results.append({"Model": "Baseline: Moving Avg (4w)", "Split": "test", **evaluate(y_te, ma_te)})

    # 2. Ridge Regression (tuned on val)
    best_ridge, best_ridge_rmse = None, float("inf")
    for alpha in [0.1, 1.0, 10.0, 50.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(X_tr_filled, y_tr)
        pred_va = pipe.predict(X_va_filled)
        rmse = root_mean_squared_error(y_va, np.clip(pred_va, 0, None))
        if rmse < best_ridge_rmse:
            best_ridge_rmse = rmse
            best_ridge = pipe

    val_preds["Ridge Regression"] = best_ridge.predict(X_va_filled)
    test_preds["Ridge Regression"] = best_ridge.predict(X_te_filled)
    results.append({"Model": "Ridge Regression", "Split": "val", **evaluate(y_va, val_preds["Ridge Regression"])})
    results.append({"Model": "Ridge Regression", "Split": "test", **evaluate(y_te, test_preds["Ridge Regression"])})

    # 3. Random Forest Regressor (tuned on val)
    best_rf, best_rf_rmse = None, float("inf")
    for depth in [8, 12, 16]:
        rf = RandomForestRegressor(n_estimators=200, max_depth=depth, random_state=42, n_jobs=-1)
        rf.fit(X_tr_filled, y_tr)
        pred_va = rf.predict(X_va_filled)
        rmse = root_mean_squared_error(y_va, np.clip(pred_va, 0, None))
        if rmse < best_rf_rmse:
            best_rf_rmse = rmse
            best_rf = rf

    val_preds["Random Forest"] = best_rf.predict(X_va_filled)
    test_preds["Random Forest"] = best_rf.predict(X_te_filled)
    results.append({"Model": "Random Forest", "Split": "val", **evaluate(y_va, val_preds["Random Forest"])})
    results.append({"Model": "Random Forest", "Split": "test", **evaluate(y_te, test_preds["Random Forest"])})

    # 4. XGBoost Regressor (tuned on val)
    best_xgb, best_xgb_rmse = None, float("inf")
    for depth in [3, 4, 6]:
        xgb = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=depth,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(X_tr_filled, y_tr)
        pred_va = xgb.predict(X_va_filled)
        rmse = root_mean_squared_error(y_va, np.clip(pred_va, 0, None))
        if rmse < best_xgb_rmse:
            best_xgb_rmse = rmse
            best_xgb = xgb

    val_preds["XGBoost"] = best_xgb.predict(X_va_filled)
    test_preds["XGBoost"] = best_xgb.predict(X_te_filled)
    results.append({"Model": "XGBoost", "Split": "val", **evaluate(y_va, val_preds["XGBoost"])})
    results.append({"Model": "XGBoost", "Split": "test", **evaluate(y_te, test_preds["XGBoost"])})

    # 5. SARIMA (classical time-series per meal slot)
    sarima_va = fit_predict_sarima(tr, va)
    sarima_te = fit_predict_sarima(pd.concat([tr, va]), te)
    results.append({"Model": "SARIMA", "Split": "val", **evaluate(y_va, sarima_va)})
    results.append({"Model": "SARIMA", "Split": "test", **evaluate(y_te, sarima_te)})

    # Save metrics table
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(os.path.join(data_dir, "model_metrics.csv"), index=False)

    print("\n=== Model Evaluation Summary ===")
    print(metrics_df[metrics_df["Split"] == "test"].to_string(index=False))

    # Select best ML model based on validation RMSE
    ml_models = {
        "Ridge Regression": best_ridge,
        "Random Forest": best_rf,
        "XGBoost": best_xgb,
    }
    val_rmses = {name: evaluate(y_va, val_preds[name])["RMSE"] for name in ml_models}
    best_name = min(val_rmses, key=val_rmses.get)
    best_model = ml_models[best_name]
    print(f"\nBest model on validation set: {best_name} (Val RMSE={val_rmses[best_name]})")

    # Save best model + medians for Streamlit
    joblib.dump({"model": best_model, "name": best_name, "medians": medians, "features": FEATURE_COLS},
                os.path.join(models_dir, "best_model.joblib"))

    # Save test predictions for waste.py
    pred_out = te[["date", "meal_slot"]].copy()
    pred_out["predicted_demand"] = np.round(np.clip(test_preds[best_name], 0, None)).astype(int)
    pred_out.to_csv(os.path.join(data_dir, "predictions.csv"), index=False)

    # Save future predictions for next week
    fut_out = fut[["date", "meal_slot", "menu_item"]].copy()
    fut_out["predicted_demand"] = np.round(np.clip(best_model.predict(X_fut_filled), 0, None)).astype(int)
    fut_out.to_csv(os.path.join(data_dir, "future_predictions.csv"), index=False)

    # Save feature importance from best tree model (XGBoost or Random Forest)
    imp_model = best_model if hasattr(best_model, "feature_importances_") else best_xgb
    fi_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": imp_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    fi_df.to_csv(os.path.join(data_dir, "feature_importance.csv"), index=False)

    print(f"Saved predictions to {os.path.join(data_dir, 'predictions.csv')}")
    print(f"Saved best model to {os.path.join(models_dir, 'best_model.joblib')}")


if __name__ == "__main__":
    main()

"""
train.py - trains and compares the demand models (CS351 SE-16).

Models:
  baselines: naive (same meal last week), 4-week moving average of the slot
  ML: Ridge, Random Forest, XGBoost (small grid on the validation split)
  time series: SARIMAX per meal slot, with calendar flags as exogenous inputs

The best ML model on validation RMSE is saved and used for the test predictions
(waste.py reads them) and the next-week forecast (dashboard).

Writes to data/processed/: predictions.csv, future_predictions.csv,
model_metrics.csv, feature_importance.csv. Model goes to models/best_model.joblib.

Run from food-demand/:  py src/train.py   (python3 on Mac/Linux)
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")  # statsmodels prints a lot of convergence warnings

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_COLS, TARGET  # noqa: E402

# calendar columns known in advance, used as exog inputs for SARIMAX
SARIMAX_EXOG = ["summer", "enrol_mult", "is_friday", "is_favourite", "exam_weekend",
                "is_exam_week", "is_holiday", "makeup_class_day", "is_event", "rainy",
                "is_first_day_back"]


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)  # negative plates make no sense
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE": round(mape(y_true, y_pred), 2),
    }


def sarimax_exog(df):
    ex = df[SARIMAX_EXOG].astype(float).copy()
    # weekday dummies instead of a seasonal term, because closed days leave gaps
    # in the series and a lag of 7 rows is not always 7 days
    for d in range(7):
        ex[f"dow_{d}"] = (df["dow"] == d).astype(float)
    return ex.values


def fit_predict_sarimax(train_df, target_df):
    """SARIMAX(1,0,1) per meal slot, trained on train_df, forecasting all of target_df."""
    preds = pd.Series(index=target_df.index, dtype=float)
    for slot in target_df["meal_slot"].unique():
        tr = train_df[train_df["meal_slot"] == slot].sort_values("date")
        te = target_df[target_df["meal_slot"] == slot].sort_values("date")
        y = tr[TARGET].astype(float).values
        try:
            res = SARIMAX(y, exog=sarimax_exog(tr), order=(1, 0, 1),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            preds.loc[te.index] = res.forecast(steps=len(te), exog=sarimax_exog(te))
        except Exception as e:
            print(f"SARIMAX failed for {slot} ({e}), using the slot mean")
            preds.loc[te.index] = y.mean()
    return np.clip(preds.values, 0, None)


def tune(make_model, params, X_tr, y_tr, X_va, y_va):
    """Fit one model per parameter value and keep the one with the lowest val RMSE."""
    best, best_rmse = None, float("inf")
    for p in params:
        m = make_model(p).fit(X_tr, y_tr)
        rmse = root_mean_squared_error(y_va, np.clip(m.predict(X_va), 0, None))
        print(f"  {p}: val RMSE {rmse:.2f}")
        if rmse < best_rmse:
            best, best_rmse = m, rmse
    return best


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["date"])
    fut = pd.read_csv(os.path.join(data_dir, "future_features.csv"), parse_dates=["date"])

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    # only the first ~81 rows (Sep 2023) have missing lags, fill them with train medians
    medians = tr[FEATURE_COLS].median()
    X_tr = tr[FEATURE_COLS].fillna(medians)
    X_va = va[FEATURE_COLS].fillna(medians)
    X_te = te[FEATURE_COLS].fillna(medians)
    X_fut = fut[FEATURE_COLS].fillna(medians)
    y_tr, y_va, y_te = tr[TARGET], va[TARGET], te[TARGET]

    results = []

    def add(name, pred_va, pred_te):
        results.append({"Model": name, "Split": "val", **evaluate(y_va, pred_va)})
        results.append({"Model": name, "Split": "test", **evaluate(y_te, pred_te)})

    # baselines (no learning)
    add("Baseline: naive (last week)", va["lag_same_meal_term"], te["lag_same_meal_term"])
    add("Baseline: moving avg (4 weeks)",
        va["slot_mean_prev_4weeks"].fillna(y_tr.mean()),
        te["slot_mean_prev_4weeks"].fillna(y_tr.mean()))

    print("Ridge alpha:")
    ridge = tune(lambda a: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=a))]),
                 [0.1, 1.0, 10.0, 50.0], X_tr, y_tr, X_va, y_va)
    print("Random Forest max_depth:")
    rf = tune(lambda d: RandomForestRegressor(n_estimators=200, max_depth=d,
                                              random_state=42, n_jobs=-1),
              [8, 12, 16], X_tr, y_tr, X_va, y_va)
    print("XGBoost max_depth:")
    xgb = tune(lambda d: XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=d,
                                      subsample=0.8, colsample_bytree=0.8,
                                      random_state=42, n_jobs=-1),
               [3, 4, 6], X_tr, y_tr, X_va, y_va)

    ml_models = {"Ridge Regression": ridge, "Random Forest": rf, "XGBoost": xgb}
    for name, m in ml_models.items():
        add(name, m.predict(X_va), m.predict(X_te))

    # SARIMAX: val forecast trained on train, test forecast trained on train + val
    print("Fitting SARIMAX (takes a few seconds)...")
    add("SARIMAX", fit_predict_sarimax(tr, va), fit_predict_sarimax(pd.concat([tr, va]), te))

    metrics = pd.DataFrame(results)
    metrics.to_csv(os.path.join(data_dir, "model_metrics.csv"), index=False)
    print("\nTest results (Fall 2026):")
    print(metrics[metrics["Split"] == "test"].to_string(index=False))

    # pick the final model on validation only, test is just for reporting
    val_rmse = {n: evaluate(y_va, m.predict(X_va))["RMSE"] for n, m in ml_models.items()}
    best_name = min(val_rmse, key=val_rmse.get)
    best = ml_models[best_name]
    print(f"\nBest on validation: {best_name} (val RMSE {val_rmse[best_name]})")

    joblib.dump({"model": best, "name": best_name, "medians": medians, "features": FEATURE_COLS},
                os.path.join(models_dir, "best_model.joblib"))

    pred_out = te[["date", "meal_slot"]].copy()
    pred_out["predicted_demand"] = np.round(np.clip(best.predict(X_te), 0, None)).astype(int)
    pred_out.to_csv(os.path.join(data_dir, "predictions.csv"), index=False)

    fut_out = fut[["date", "meal_slot", "menu_item"]].copy()
    fut_out["predicted_demand"] = np.round(np.clip(best.predict(X_fut), 0, None)).astype(int)
    fut_out.to_csv(os.path.join(data_dir, "future_predictions.csv"), index=False)

    # Ridge has no feature_importances_, so fall back to XGBoost in that case
    imp_model = best if hasattr(best, "feature_importances_") else xgb
    imp_name = best_name if imp_model is best else "XGBoost"
    fi = pd.DataFrame({"feature": FEATURE_COLS, "importance": imp_model.feature_importances_,
                       "model": imp_name}).sort_values("importance", ascending=False)
    fi.to_csv(os.path.join(data_dir, "feature_importance.csv"), index=False)

    print("Saved predictions, metrics and models/best_model.joblib")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
waste.py  -  Food waste estimation module (CS351 SE-16).

Idea: the mess cooks `prepared` plates. Students actually want `demand` plates.
    served   = min(demand, prepared)
    leftover = prepared - served          (cooked but not eaten  -> food waste)
    shortage = demand - served            (students who missed out)
We turn leftover plates into kg and rupees, and compare two plans:
    1) the staff's current practice   (`staff_prepared` column in the data)
    2) "AI plan": cook  ceil(predicted_demand x (1 + buffer) / 10) x 10   plates

Input:  a CSV with at least  date, meal_slot, meals_demanded, staff_prepared, predicted_demand
        (e.g. features.csv test rows + the model's predictions in `predicted_demand`).
Output: per-meal table (data/processed/waste_per_meal.csv) and printed summary.

Usage:
  python src/waste.py --pred data/processed/predictions.csv   # Naik's model output
  python src/waste.py --demo        # no model yet: uses a naive forecast (last week's same meal)
  python src/waste.py --demo --buffer 0.05
In code:  from waste import plan_from_forecast, evaluate_plan, compare, buffer_sweep
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# ASSUMPTIONS (not measured; cite in the report, easy to change here)
KG_PER_PLATE = {"Breakfast": 0.25, "Lunch": 0.35, "Dinner": 0.40}      # cooked food per plate
COST_PER_PLATE_PKR = {"Breakfast": 120, "Lunch": 180, "Dinner": 220}  # ingredient + fuel cost
BATCH = 10            # kitchen cooks in batches of 10 plates (same as the simulation)
DEFAULT_BUFFER = 0.08  # safety margin on top of the forecast


def plan_from_forecast(pred, buffer=DEFAULT_BUFFER, batch=BATCH):
    """Plates to cook for a forecast: add a safety buffer, round up to the batch size."""
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return (np.ceil(pred * (1 + buffer) / batch) * batch).astype(int)


def evaluate_plan(df, prepared_col, demand_col="meals_demanded"):
    """Per-meal outcome of cooking `prepared_col` plates when `demand_col` students come."""
    prep = df[prepared_col].astype(float)
    dem = df[demand_col].astype(float)
    served = np.minimum(prep, dem)
    out = pd.DataFrame({
        "prepared": prep, "served": served,
        "leftover": prep - served, "shortage": dem - served})
    kg = df.meal_slot.map(KG_PER_PLATE)
    cost = df.meal_slot.map(COST_PER_PLATE_PKR)
    out["waste_kg"] = out.leftover * kg
    out["waste_cost_pkr"] = out.leftover * cost
    return out


def summarize(res, label):
    """One-row summary of an evaluate_plan() result."""
    prep, lo, sh = res.prepared.sum(), res.leftover.sum(), res.shortage.sum()
    demand = res.served.sum() + sh
    return {
        "plan": label,
        "meals": len(res),
        "plates_prepared": int(prep),
        "leftover_plates": int(lo),
        "waste_rate_%": round(100 * lo / prep, 2) if prep else 0.0,
        "waste_kg": round(res.waste_kg.sum(), 1),
        "waste_cost_pkr": int(res.waste_cost_pkr.sum()),
        "short_plates": int(sh),
        "shortage_rate_%": round(100 * sh / demand, 2) if demand else 0.0,
        "meals_with_shortage": int((res.shortage > 0).sum()),
    }


def compare(df, pred_col="predicted_demand", buffer=DEFAULT_BUFFER):
    """Staff practice vs AI plan on the same meals. Returns (summary_df, per_meal_df)."""
    df = df.copy()
    df["ai_prepared"] = plan_from_forecast(df[pred_col], buffer)
    staff = evaluate_plan(df, "staff_prepared")
    ai = evaluate_plan(df, "ai_prepared")
    summary = pd.DataFrame([summarize(staff, "staff (current practice)"),
                            summarize(ai, f"AI forecast +{buffer:.0%} buffer")])
    base = summary.iloc[0]
    summary["waste_reduction_%"] = [0.0, round(
        100 * (1 - summary.iloc[1].waste_kg / base.waste_kg), 1) if base.waste_kg else 0.0]
    per_meal = df[["date", "meal_slot", "menu_item", "meals_demanded", pred_col,
                   "staff_prepared", "ai_prepared"]].copy() if "menu_item" in df else \
        df[["date", "meal_slot", "meals_demanded", pred_col, "staff_prepared", "ai_prepared"]].copy()
    for name, r in (("staff", staff), ("ai", ai)):
        for c in ("leftover", "shortage", "waste_kg", "waste_cost_pkr"):
            per_meal[f"{name}_{c}"] = r[c].values
    return summary, per_meal


def buffer_sweep(df, pred_col="predicted_demand", buffers=(0, .02, .05, .08, .10, .15, .20)):
    """Trade-off table: more buffer -> more waste, fewer shortages. Good for the report/dashboard."""
    rows = []
    for b in buffers:
        d = df.copy()
        d["ai_prepared"] = plan_from_forecast(d[pred_col], b)
        rows.append({"buffer_%": int(round(b * 100)), **summarize(
            evaluate_plan(d, "ai_prepared"), f"+{b:.0%}")})
    return pd.DataFrame(rows).drop(columns="plan")


def by_slot(per_meal):
    """Waste kg per meal slot, staff vs AI."""
    return per_meal.groupby("meal_slot")[["staff_waste_kg", "ai_waste_kg",
                                          "staff_shortage", "ai_shortage"]].sum().round(1)


def naive_forecast(feats):
    """Placeholder model so this module runs before the real model exists:
    'same meal as last week' (falls back to the recent slot average)."""
    return feats["lag_same_meal_term"].fillna(feats["slot_mean_prev_week"])


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pred", help="CSV with date, meal_slot, predicted_demand "
                                  "(+ meals_demanded, staff_prepared, or they are joined "
                                  "from features.csv)")
    g.add_argument("--demo", action="store_true", help="use the naive forecast on the test split")
    ap.add_argument("--features", default=str(PROCESSED / "features.csv"))
    ap.add_argument("--split", default="test", help="which split to score (train/val/test/all)")
    ap.add_argument("--buffer", type=float, default=DEFAULT_BUFFER)
    ap.add_argument("--out", default=str(PROCESSED / "waste_per_meal.csv"))
    a = ap.parse_args()

    feats = pd.read_csv(a.features, parse_dates=["date"])
    if a.demo:
        df = feats.copy()
        df["predicted_demand"] = naive_forecast(df)
        print("DEMO: naive forecast = last week's same meal (replace with the real model)\n")
    else:
        pred = pd.read_csv(a.pred, parse_dates=["date"])
        need = ["meals_demanded", "staff_prepared", "menu_item", "split"]
        missing = [c for c in need if c not in pred.columns]
        df = pred.merge(feats[["date", "meal_slot"] + missing], on=["date", "meal_slot"],
                        how="left") if missing else pred
    if a.split != "all" and "split" in df:
        df = df[df.split == a.split]
    df = df.dropna(subset=["predicted_demand", "meals_demanded"]).reset_index(drop=True)

    summary, per_meal = compare(df, buffer=a.buffer)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"Scored {len(df)} meals ({df.date.min().date()} .. {df.date.max().date()})\n")
    print(summary.T.to_string(header=False), "\n")
    print("By meal slot:\n", by_slot(per_meal), "\n")
    print("Buffer trade-off (AI plan):\n", buffer_sweep(df).to_string(index=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    per_meal.to_csv(a.out, index=False)
    print(f"\nper-meal table -> {a.out}")


if __name__ == "__main__":
    main()

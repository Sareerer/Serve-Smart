#!/usr/bin/env python3
"""
features.py  -  Feature engineering for the campus mess demand model (CS351 SE-16).

Reads  data/raw/simulated_dining.csv  and  data/raw/calendar.csv
Writes data/processed/features.csv          one row per (open day x meal slot), with
                                            features, the target and a train/val/test split
       data/processed/future_features.csv   the same features for the next open days
                                            (no target), ready for a forecast/dashboard

Design rule (no leakage): every lag/rolling feature only uses demand from at least
7 days before the row's date. So the features of the next 7 days can be computed
today, which matches how a mess manager would plan a week ahead.

Usage:  py src/features.py                 (default paths)
        py src/features.py --horizon 7     (future rows: next 7 calendar days, the max with exact lags)
In code: from features import build_features, FEATURE_COLS, TARGET
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "meals_demanded"
SLOTS = ["Breakfast", "Lunch", "Dinner"]
MIN_GAP_DAYS = 7      # lags only use data at least this many days old

# Time-based split (never shuffle time series)
TRAIN_END = "2026-01-17"   # Fall2023 .. Fall2025
VAL_END = "2026-08-28"     # Spring2026 + Summer2026
#                            test = Fall2026 (29 Aug .. 7 Dec 2026)

MENU_CATEGORIES = ["bread_breakfast", "chicken_curry", "chicken_rice", "egg_breakfast",
                   "lentil_bean", "lentil_rice", "lentil_veg", "paratha_breakfast",
                   "rice_special", "sandwich_breakfast", "stew", "sweet_breakfast",
                   "veg_curry"]

FEATURE_COLS = (
    # calendar
    ["dow", "is_weekend", "is_friday", "dow_sin", "dow_cos", "month", "month_sin",
     "month_cos", "week_of_term", "days_into_term", "days_to_term_end",
     "is_exam_week", "is_final_exam", "is_midterm_exam", "exam_weekend",
     "days_to_next_exam", "is_holiday", "makeup_class_day", "is_orientation",
     "summer", "enrol_mult", "days_since_reopen", "is_first_day_back",
     "is_event", "rainy"]
    # meal slot and menu
    + ["slot_breakfast", "slot_lunch", "slot_dinner", "is_favourite", "has_chicken",
       "has_rice", "fav_weekend"]
    + [f"cat_{c}" for c in MENU_CATEGORIES]
    # history (all >= 7 days old)
    + ["lag_same_meal", "days_since_same_meal", "roll4_same_meal",
       "slot_mean_prev_week", "slot_mean_prev_4weeks", "lag_same_meal_term"]
)


def load_raw(raw_dir):
    raw_dir = Path(raw_dir)
    dining = pd.read_csv(raw_dir / "simulated_dining.csv", parse_dates=["date"])
    cal = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    menu = pd.read_csv(raw_dir / "menu.csv")
    for df in (dining, cal):
        if "holiday" in df:
            df["holiday"] = df["holiday"].fillna("")
    cal["exam_kind"] = cal["exam_kind"].fillna("")
    cal["term"] = cal["term"].fillna("")
    return dining, cal, menu


def calendar_features(cal):
    """Per-day features computed from the calendar alone (known in advance)."""
    c = cal.sort_values("date").reset_index(drop=True).copy()
    d = c["date"]
    c["dow"] = d.dt.day_of_week
    c["is_weekend"] = (c.dow >= 5).astype(int)
    c["is_friday"] = (c.dow == 4).astype(int)
    c["dow_sin"] = np.sin(2 * np.pi * c.dow / 7)
    c["dow_cos"] = np.cos(2 * np.pi * c.dow / 7)
    c["month"] = d.dt.month
    c["month_sin"] = np.sin(2 * np.pi * (c.month - 1) / 12)
    c["month_cos"] = np.cos(2 * np.pi * (c.month - 1) / 12)

    # position inside the term
    open_ = c.status.eq("open")
    term_start = c[c.term != ""].groupby("term").date.min()
    term_end = c[c.term != ""].groupby("term").date.max()
    c["days_into_term"] = (d - c.term.map(term_start)).dt.days
    c["days_to_term_end"] = (c.term.map(term_end) - d).dt.days
    c["week_of_term"] = c["days_into_term"] // 7 + 1

    c["is_final_exam"] = c.exam_kind.eq("final").astype(int)
    c["is_midterm_exam"] = c.exam_kind.eq("midterm").astype(int)
    c["is_holiday"] = c.holiday.ne("").astype(int)
    c["is_orientation"] = c.phase.eq("orientation").astype(int)

    # days until the next exam-week day (capped at 60)
    exam_dates = c.loc[c.is_exam_week == 1, "date"].values
    nxt = np.searchsorted(exam_dates, d.values)
    nxt_date = pd.Series(exam_dates[np.minimum(nxt, len(exam_dates) - 1)], index=c.index)
    nxt_date = nxt_date.where(nxt < len(exam_dates))
    c["days_to_next_exam"] = ((nxt_date - d).dt.days).fillna(60).clip(upper=60)

    # days since the mess re-opened after a closure/term break (first days back are odd)
    reopen = open_ & ~open_.shift(1, fill_value=False)
    last_reopen = d.where(reopen).ffill()
    c["days_since_reopen"] = (d - last_reopen).dt.days.fillna(0).clip(upper=60)
    c["is_first_day_back"] = (open_ & (c.days_since_reopen == 0)).astype(int)
    return c


def history_features(df):
    """Lag/rolling demand features. df: one row per (date, slot), sorted, with TARGET
    (NaN for future rows). Only demand >= MIN_GAP_DAYS old is used."""
    df = df.sort_values(["date", "meal_slot"]).reset_index(drop=True)
    out = pd.DataFrame(index=df.index)

    # 1) "same meal" = same weekday + same slot (the weekly menu repeats, so same dish)
    g = df.groupby(["dow", "meal_slot"], sort=False)
    prev_date = g["date"].shift(1)
    out["lag_same_meal"] = g[TARGET].shift(1)
    out["days_since_same_meal"] = (df.date - prev_date).dt.days
    out["roll4_same_meal"] = g[TARGET].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    # same meal, but only if it was in the same term (summer vs normal term differ a lot)
    same_term = g["term"].shift(1).eq(df.term)
    out["lag_same_meal_term"] = out["lag_same_meal"].where(same_term)

    # 2) slot-level average over calendar windows that end >= 7 days ago
    for slot in df.meal_slot.unique():
        m = df.meal_slot == slot
        s = df.loc[m].set_index("date")[TARGET].dropna()
        daily = s.asfreq("D")                       # gaps (closed days) become NaN
        w1 = daily.rolling(7, min_periods=1).mean().shift(MIN_GAP_DAYS, freq="D")
        w4 = daily.rolling(28, min_periods=1).mean().shift(MIN_GAP_DAYS, freq="D")
        dates = df.loc[m, "date"]
        out.loc[m, "slot_mean_prev_week"] = w1.reindex(dates).values
        out.loc[m, "slot_mean_prev_4weeks"] = w4.reindex(dates).values

    # if there is no recent history, fall back to the 4-week slot mean
    out["slot_mean_prev_week"] = out["slot_mean_prev_week"].fillna(out["slot_mean_prev_4weeks"])
    out["lag_same_meal_term"] = out["lag_same_meal_term"].fillna(out["slot_mean_prev_4weeks"])
    out["days_since_same_meal"] = out["days_since_same_meal"].fillna(365).clip(upper=365)
    return pd.concat([df, out], axis=1)


def _menu_and_slot(df):
    df["slot_breakfast"] = df.meal_slot.eq("Breakfast").astype(int)
    df["slot_lunch"] = df.meal_slot.eq("Lunch").astype(int)
    df["slot_dinner"] = df.meal_slot.eq("Dinner").astype(int)
    df["fav_weekend"] = df.is_favourite * df.is_weekend
    for cat in MENU_CATEGORIES:
        df[f"cat_{cat}"] = df.menu_category.eq(cat).astype(int)
    return df


def build_features(raw_dir=ROOT / "data" / "raw", horizon_days=7):
    """Returns (features_df, future_df). future_df covers the open days in the
    `horizon_days` after the last recorded date (max 7 for exact lags)."""
    dining, cal, menu = load_raw(raw_dir)
    calf = calendar_features(cal)
    last_date = dining.date.max()

    # future rows: open calendar days after the data, x 3 slots, menu from the weekly rotation
    fut_days = calf[(calf.date > last_date) & (calf.status == "open")
                    & (calf.date <= last_date + pd.Timedelta(days=horizon_days))]
    fut = fut_days[["date"]].merge(pd.DataFrame({"meal_slot": SLOTS}), how="cross")
    fut["weekday"] = fut.date.dt.day_of_week
    fut = fut.merge(menu, on=["weekday", "meal_slot"], how="left").drop(columns="weekday")
    fut[TARGET] = np.nan

    keep = ["date", "meal_slot", "menu_item", "menu_category", "has_chicken", "has_rice",
            "is_favourite", TARGET, "prepared_qty", "meals_served", "leftover", "shortage"]
    hist = dining[keep]
    allrows = pd.concat([hist, fut], ignore_index=True)

    cal_cols = [c for c in calf.columns if c not in ("status", "holiday")]
    allrows = allrows.merge(calf[cal_cols + ["holiday"]], on="date", how="left")
    allrows = _menu_and_slot(allrows)
    allrows = history_features(allrows)

    allrows["split"] = np.select(
        [allrows.date <= TRAIN_END, allrows.date <= VAL_END, allrows.date <= last_date],
        ["train", "val", "test"], default="future")
    allrows = allrows.rename(columns={"prepared_qty": "staff_prepared"})

    front = ["date", "meal_slot", "term", "phase", "menu_item", "split", TARGET,
             "staff_prepared", "meals_served", "leftover", "shortage"]
    cols = front + [c for c in FEATURE_COLS if c not in front]
    allrows["_s"] = allrows.meal_slot.map({s: i for i, s in enumerate(SLOTS)})
    allrows = allrows.sort_values(["date", "_s"])[cols].reset_index(drop=True)
    feats = allrows[allrows.split != "future"].reset_index(drop=True)
    future = allrows[allrows.split == "future"].drop(
        columns=[TARGET, "staff_prepared", "meals_served", "leftover", "shortage"]
    ).reset_index(drop=True)
    return feats, future


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--horizon", type=int, default=7,
                    help="calendar days of future rows (lags exact up to 7)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats, future = build_features(a.raw, a.horizon)
    feats.to_csv(out / "features.csv", index=False)
    future.to_csv(out / "future_features.csv", index=False)
    n_nan = feats[FEATURE_COLS].isna().any(axis=1).sum()
    print(f"features.csv: {len(feats)} rows, {len(FEATURE_COLS)} features "
          f"({n_nan} rows with a missing lag, only at the very start)")
    print("split sizes:", feats.split.value_counts().to_dict())
    print(f"future_features.csv: {len(future)} rows "
          f"({future.date.min().date() if len(future) else '-'} .. "
          f"{future.date.max().date() if len(future) else '-'})")


if __name__ == "__main__":
    main()

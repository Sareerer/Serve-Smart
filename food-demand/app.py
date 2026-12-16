"""
Streamlit dashboard for the campus mess demand and waste project (CS351 SE-16).

Run from food-demand/ after train.py:
    py -m streamlit run app.py
"""
import os
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from waste import buffer_sweep, by_slot, compare, naive_forecast, plan_from_forecast  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
NEEDED = ["features.csv", "future_features.csv", "predictions.csv",
          "future_predictions.csv", "model_metrics.csv", "feature_importance.csv"]

st.set_page_config(page_title="Serve Smart - mess demand dashboard", layout="wide")
st.title("Serve Smart")
st.caption("Meal demand and food waste prediction system for GIKI MESS.")

missing = [f for f in NEEDED if not os.path.exists(os.path.join(DATA_DIR, f))]
if missing or not os.path.exists(MODEL_PATH):
    st.warning("Some outputs are missing. Run `py src/features.py` and `py src/train.py` first.")
    st.stop()


@st.cache_data
def load_csvs():
    def read(name, dates=True):
        return pd.read_csv(os.path.join(DATA_DIR, name), parse_dates=["date"] if dates else None)
    return (read("features.csv"), read("future_features.csv"), read("predictions.csv"),
            read("future_predictions.csv"), read("model_metrics.csv", False),
            read("feature_importance.csv", False))


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


features_df, future_feats, preds_df, future_preds, metrics_df, feat_imp = load_csvs()
bundle = load_model()

st.sidebar.write(f"Model in use: **{bundle['name']}**")
buffer_pct = st.sidebar.slider(
    "Safety buffer (%)", 0, 20, 8, 1,
    help="Added on top of the forecast, then rounded up to a batch of 10 plates.")
buffer = buffer_pct / 100

tab_week, tab_waste, tab_models, tab_whatif = st.tabs(
    ["Next week", "Waste", "Model comparison", "What-if"])

with tab_week:
    st.subheader("Forecast and cooking plan for next week")
    plan = future_preds.copy()
    plan["cook"] = plan_from_forecast(plan["predicted_demand"], buffer=buffer)
    plan["day"] = plan["date"].dt.strftime("%a %d %b")
    st.dataframe(plan[["day", "meal_slot", "menu_item", "predicted_demand", "cook"]]
                 .rename(columns={"meal_slot": "slot", "menu_item": "menu",
                                  "predicted_demand": "forecast (plates)",
                                  "cook": f"cook with +{buffer_pct}%"}),
                 hide_index=True)
    fig = px.bar(plan, x="day", y="predicted_demand", color="meal_slot", barmode="group",
                 category_orders={"meal_slot": ["Breakfast", "Lunch", "Dinner"]},
                 labels={"predicted_demand": "plates", "day": "", "meal_slot": "slot"})
    st.plotly_chart(fig)

with tab_waste:
    st.subheader("Staff practice vs our plan, Fall 2026")
    test_df = features_df[features_df["split"] == "test"].merge(
        preds_df, on=["date", "meal_slot"], how="inner")
    summary, per_meal = compare(test_df, buffer=buffer)
    staff, ours = summary.iloc[0], summary.iloc[1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Staff waste (kg)", f"{staff['waste_kg']:,.0f}")
    c2.metric("Our plan waste (kg)", f"{ours['waste_kg']:,.0f}",
              f"-{ours['waste_reduction_%']:.0f}%", delta_color="inverse")
    c3.metric("Waste cost saved (PKR)", f"{staff['waste_cost_pkr'] - ours['waste_cost_pkr']:,}")
    c4.metric("Shortage rate, staff vs ours",
              f"{staff['shortage_rate_%']:.1f}% vs {ours['shortage_rate_%']:.1f}%")

    st.write("By meal slot")
    st.dataframe(by_slot(per_meal))

    st.write("Buffer trade-off: more buffer means more waste but fewer shortages")
    sweep = buffer_sweep(test_df)
    c5, c6 = st.columns(2)
    c5.plotly_chart(px.line(sweep, x="buffer_%", y="waste_kg", markers=True))
    c6.plotly_chart(px.line(sweep, x="buffer_%", y="shortage_rate_%", markers=True))

    st.write("Staff vs. AI plan vs. Naive baseline")
    naive_df = test_df.copy()
    naive_df["predicted_demand"] = naive_forecast(naive_df)
    naive_summary, _ = compare(naive_df, buffer=buffer)
    comp_df = pd.DataFrame({
        "Plan": ["Staff practice", f"AI +{buffer_pct}%", f"Naive +{buffer_pct}%"],
        "Waste (kg)": [staff["waste_kg"], ours["waste_kg"], naive_summary.iloc[1]["waste_kg"]],
        "Shortage (%)": [staff["shortage_rate_%"], ours["shortage_rate_%"], naive_summary.iloc[1]["shortage_rate_%"]],
    })
    c7, c8 = st.columns(2)
    c7.plotly_chart(px.bar(comp_df, x="Plan", y="Waste (kg)", color="Plan", title="Food wasted (kg)"))
    c8.plotly_chart(px.bar(comp_df, x="Plan", y="Shortage (%)", color="Plan", title="Students not served (%)"))

with tab_models:
    st.subheader("Error of each model")
    split = st.radio("Split", ["test", "val"], horizontal=True)
    st.dataframe(metrics_df[metrics_df["Split"] == split].sort_values("RMSE"), hide_index=True)
    st.caption("The final model is picked on validation RMSE; test is only used for these numbers.")
    st.plotly_chart(px.bar(metrics_df[metrics_df["Split"] == split].sort_values("MAE", ascending=True),
                           x="MAE", y="Model", orientation="h", title=f"MAE comparison ({split})"))

    imp_from = feat_imp["model"].iloc[0] if "model" in feat_imp else "tree model"
    st.subheader(f"Top 15 features ({imp_from})")
    top = feat_imp.head(15).sort_values("importance")
    st.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h"))

with tab_whatif:
    st.subheader("What if something changes next week?")
    st.write("Pick a meal from next week and switch on a condition to see how the forecast moves.")
    days = sorted(future_feats["date"].unique())
    c1, c2 = st.columns(2)
    day = c1.selectbox("Day", days, format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
    slot = c2.selectbox("Meal", ["Breakfast", "Lunch", "Dinner"])
    row = future_feats[(future_feats["date"] == day) & (future_feats["meal_slot"] == slot)].iloc[0]
    st.write(f"Menu: {row['menu_item']}")

    c3, c4, c5, c6 = st.columns(4)
    exam = c3.checkbox("Exam week", value=bool(row["is_exam_week"]))
    holiday = c4.checkbox("Public holiday", value=bool(row["is_holiday"]))
    event = c5.checkbox("Campus event", value=bool(row["is_event"]))
    rain = c6.checkbox("Rain", value=bool(row["rainy"]))

    X = row[bundle["features"]].copy()
    base = float(bundle["model"].predict(
        pd.DataFrame([X]).astype(float).fillna(bundle["medians"]))[0])
    X["is_exam_week"], X["is_holiday"], X["is_event"], X["rainy"] = (
        int(exam), int(holiday), int(event), int(rain))
    if exam and not (row["is_final_exam"] or row["is_midterm_exam"]):
        X["is_final_exam"] = 1  # the next exam week in our calendar is the final
    if not exam:
        X["is_final_exam"] = X["is_midterm_exam"] = 0
    new = float(bundle["model"].predict(
        pd.DataFrame([X]).astype(float).fillna(bundle["medians"]))[0])
    new = max(0, round(new))

    m1, m2, m3 = st.columns(3)
    m1.metric("Forecast (plates)", new, new - max(0, round(base)))
    m2.metric(f"Cook (+{buffer_pct}%)", int(plan_from_forecast([new], buffer=buffer)[0]))
    m3.metric("Expected leftover if forecast is right",
              int(plan_from_forecast([new], buffer=buffer)[0]) - new)
    st.caption("History features (last week's demand etc.) stay as they are. "
               "Tree models only react to a condition if it mattered in the training data.")

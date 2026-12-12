"""
Streamlit Dashboard for AI-Based Food Waste & Meal Demand Prediction (Naik Alam).

Run from food-demand/:
    streamlit run app.py
"""

import os
import sys
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from waste import compare, buffer_sweep, by_slot, plan_from_forecast

st.set_page_config(
    page_title="Campus Dining AI Demand & Waste Dashboard",
    page_icon="🍽️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")


@st.cache_data
def load_data():
    features = pd.read_csv(os.path.join(DATA_DIR, "features.csv"), parse_dates=["date"])
    preds = pd.read_csv(os.path.join(DATA_DIR, "predictions.csv"), parse_dates=["date"])
    future_preds = pd.read_csv(os.path.join(DATA_DIR, "future_predictions.csv"), parse_dates=["date"])
    metrics = pd.read_csv(os.path.join(DATA_DIR, "model_metrics.csv"))
    feat_imp = pd.read_csv(os.path.join(DATA_DIR, "feature_importance.csv"))
    return features, preds, future_preds, metrics, feat_imp


st.title("🍽️ AI-Based Food Waste & Meal Demand Prediction")
st.caption("Campus Dining Decision-Support Dashboard")

# Check that training outputs exist
required_files = [
    os.path.join(DATA_DIR, "predictions.csv"),
    os.path.join(DATA_DIR, "future_predictions.csv"),
    os.path.join(DATA_DIR, "model_metrics.csv"),
    os.path.join(DATA_DIR, "feature_importance.csv"),
]
if not all(os.path.exists(p) for p in required_files):
    st.warning("Training outputs not found yet. Please run `python src/train.py` first.")
    st.stop()

features_df, preds_df, future_preds_df, metrics_df, feat_imp_df = load_data()

if os.path.exists(MODEL_PATH):
    bundle = joblib.load(MODEL_PATH)
    st.sidebar.success(f"Active Model: **{bundle['name']}**")

buffer_pct = st.sidebar.slider(
    "Safety Buffer (%)",
    min_value=0,
    max_value=20,
    value=8,
    step=1,
    help="Extra percentage added to predicted demand (rounded up to batches of 10) to avoid shortages.",
)
buffer = buffer_pct / 100.0

tab0, tab1, tab2, tab3 = st.tabs([
    "🔮 Live Meal Predictor",
    "📅 Next Week Forecast & Kitchen Plan",
    "♻️ Waste & Shortage Impact (Test Set)",
    "📊 Model Comparison & Feature Importance",
])

with tab0:
    st.subheader("Live Meal Demand & Preparation Predictor")
    st.write("Enter meal and day conditions below to run live AI inference using the trained model.")

    c1, c2, c3 = st.columns(3)
    with c1:
        sel_date = st.date_input("Date", value=pd.to_datetime("2026-12-10"))
        sel_slot = st.selectbox("Meal Slot", sorted(features_df["meal_slot"].unique()))
    with c2:
        slot_menus = sorted(features_df[features_df["meal_slot"] == sel_slot]["menu_item"].unique())
        sel_menu = st.selectbox("Menu Item", slot_menus)
        is_exam = st.checkbox("Exam Week (Midterm / Final)")
    with c3:
        is_holiday = st.checkbox("Public Holiday")
        is_event = st.checkbox("Campus Event")
        is_rain = st.checkbox("Rainy Day")

    if st.button("Predict Demand", type="primary"):
        # Use the most recent matching (meal_slot, menu_item) row as a base feature template
        base_rows = features_df[
            (features_df["meal_slot"] == sel_slot) & (features_df["menu_item"] == sel_menu)
        ]
        if base_rows.empty:
            base_rows = features_df[features_df["meal_slot"] == sel_slot]
        row = base_rows.iloc[-1][bundle["features"]].copy()

        # Update calendar & event features from user inputs
        dt = pd.Timestamp(sel_date)
        dow = dt.dayofweek
        if "day_of_week" in row.index:
            row["day_of_week"] = dow
        if "is_weekend" in row.index:
            row["is_weekend"] = int(dow >= 5)
        if "is_friday" in row.index:
            row["is_friday"] = int(dow == 4)
        if "month" in row.index:
            row["month"] = dt.month
        if "is_exam_week" in row.index:
            row["is_exam_week"] = int(is_exam)
        if "is_holiday" in row.index:
            row["is_holiday"] = int(is_holiday)
        if "campus_event" in row.index:
            row["campus_event"] = int(is_event)
        if "rain" in row.index:
            row["rain"] = int(is_rain)

        X_live = pd.DataFrame([row]).fillna(bundle["medians"])
        pred_demand = int(round(max(0.0, float(bundle["model"].predict(X_live)[0]))))
        rec_prep = int(plan_from_forecast([pred_demand], buffer=buffer)[0])
        est_leftover = max(0, rec_prep - pred_demand)

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Demand (plates)", f"{pred_demand}")
        m2.metric(f"Recommended Prep (+{buffer_pct}% buffer)", f"{rec_prep}")
        m3.metric("Expected Leftover (plates)", f"{est_leftover}")

with tab1:
    st.subheader("Next Week Meal Demand Forecast & Recommended Preparation")
    plan_df = future_preds_df.copy()
    plan_df["recommended_prep"] = plan_from_forecast(plan_df["predicted_demand"], buffer=buffer)
    st.dataframe(plan_df, use_container_width=True)

    fig_next = px.bar(
        plan_df,
        x="date",
        y=["predicted_demand", "recommended_prep"],
        color_discrete_sequence=["#4C78A8", "#54A24B"],
        barmode="group",
        facet_col="meal_slot",
        title="Predicted Demand vs. Recommended Preparation by Meal Slot",
    )
    st.plotly_chart(fig_next, use_container_width=True)

with tab2:
    st.subheader("Staff Practice vs. AI Plan (Fall 2026 Test Set)")
    test_df = features_df[features_df["split"] == "test"].merge(
        preds_df, on=["date", "meal_slot"], how="inner"
    )
    summary, per_meal = compare(test_df, buffer=buffer)

    staff_row = summary.iloc[0]
    ai_row = summary.iloc[1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Staff Waste (kg)", f"{staff_row['waste_kg']:,.1f}")
    col2.metric("AI Plan Waste (kg)", f"{ai_row['waste_kg']:,.1f}")
    col3.metric("Waste Reduction", f"{ai_row['waste_reduction_%']:.1f}%")
    col4.metric("AI Shortage Rate", f"{ai_row['shortage_rate_%']:.2f}%")

    st.markdown("#### Breakdown by Meal Slot")
    slot_df = by_slot(per_meal)
    st.dataframe(slot_df, use_container_width=True)

    st.markdown("#### Buffer Trade-off (Waste vs. Shortage)")
    sweep_df = buffer_sweep(test_df)
    fig_sweep = px.line(
        sweep_df,
        x="buffer_%",
        y=["waste_kg", "shortage_rate_%"],
        markers=True,
        title="Effect of Safety Buffer on Waste (kg) and Shortage (%)",
    )
    st.plotly_chart(fig_sweep, use_container_width=True)

with tab3:
    st.subheader("Model Evaluation (MAE, RMSE, MAPE)")
    split_choice = st.radio("Select Split", ["test", "val"], horizontal=True)
    st.dataframe(
        metrics_df[metrics_df["Split"] == split_choice].sort_values("RMSE"),
        use_container_width=True,
    )

    st.subheader("Top 15 Most Important Features")
    top_fi = feat_imp_df.head(15).sort_values("importance", ascending=True)
    fig_fi = px.bar(
        top_fi,
        x="importance",
        y="feature",
        orientation="h",
        title="Feature Importance (Tree Model)",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

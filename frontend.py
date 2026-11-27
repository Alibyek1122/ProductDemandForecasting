from pathlib import Path

import streamlit as st
import pandas as pd
import requests
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parent
API_URL = "http://localhost:8001"

st.set_page_config(
    page_title="Product Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Product Demand Forecasting")

st.caption(
    "Machine Learning-Based Product Demand "
    "Forecasting and Inventory Planning System"
)

# Connect to FastAPI
try:
    response = requests.get(
        f"{API_URL}/products",
        timeout=10
    )
    response.raise_for_status()

    products = pd.DataFrame(response.json())

    response = requests.get(
        f"{API_URL}/metrics",
        timeout=10
    )
    response.raise_for_status()

    metrics = response.json()

except requests.RequestException as e:
    st.error(f"FastAPI connection failed: {e}")
    st.stop()

st.sidebar.success("FastAPI Connected")

# Load historical data
@st.cache_data
def load_history():
    return pd.read_csv(
        BASE_DIR / "data" / "features.csv",
        dtype={"StockCode": str},
        parse_dates=["Week"]
    )


history = load_history()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Available Products",
    len(products)
)

col2.metric(
    "Best Model",
    metrics["best_model"]
)

col3.metric(
    "Test MAE",
    round(metrics["test_metrics"]["MAE"], 2)
)

st.divider()

# Product selection
st.subheader("Product Demand Analysis")

selected_product = st.selectbox(
    "Select Product Code",
    products["StockCode"].tolist()
)

product = products[
    products["StockCode"] == selected_product
].iloc[0]

product_history = history[
    history["StockCode"] == selected_product
].sort_values("Week")

# Historical sales chart
fig = px.line(
    product_history,
    x="Week",
    y="Quantity",
    title="Weekly Sales History",
    markers=True,
    labels={
        "Quantity": "Units Sold",
        "Week": "Date"
    }
)

st.plotly_chart(fig, use_container_width=True)

# Previous four weeks
st.subheader("Recent Weekly Sales")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Last Week", int(product["Lag_1"]))
c2.metric("2 Weeks Ago", int(product["Lag_2"]))
c3.metric("3 Weeks Ago", int(product["Lag_3"]))
c4.metric("4 Weeks Ago", int(product["Lag_4"]))

st.divider()

# Inventory planning
st.subheader("Demand Forecast")

st.write("Forecast week:", product["Week"])

current_stock = st.number_input(
    "Current Stock (units)",
    min_value=0,
    value=0,
    step=1
)

FEATURES = [
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_4",
    "Rolling_Mean_4",
    "Month",
    "WeekOfYear"
]

# Send prediction request
if st.button(
    "Predict Demand",
    type="primary",
    use_container_width=True
):

    payload = {
        feature: float(product[feature])
        for feature in FEATURES
    }

    payload["Month"] = int(product["Month"])
    payload["WeekOfYear"] = int(product["WeekOfYear"])

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=10
        )

        response.raise_for_status()
        result = response.json()

        demand = result["predicted_demand"]

        recommended_order = max(
            0, demand - current_stock
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted Demand", demand)

        col2.metric("Current Stock", current_stock)

        col3.metric(
            "Recommended Order",
            recommended_order
        )

        st.success("Prediction completed!")

    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")

st.divider()

# Model performance
st.subheader("Model Performance")

st.json(metrics["test_metrics"])

st.warning(
    "Historical dataset: 2009–2011. "
    "Forecasts are experimental. "
    "Inventory recommendations use manually entered stock "
    "and do not include supplier lead times."
)
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")
st.title("📊 Retail Sales Forecast Dashboard")
st.markdown("Visualizing historical sales and forecasted sales")

# ----------------- LOAD DATA -----------------
actual_path = "data/processed/daily_sales.csv"
forecast_path = "data/processed/sales_forecast.csv"

# Load actual sales
if not os.path.exists(actual_path):
    st.error("Processed sales data not found. Run preprocessing first.")
    st.stop()
else:
    actual = pd.read_csv(actual_path)
    actual['Order Date'] = pd.to_datetime(actual['Order Date'])
    actual.rename(columns={'Sales': 'Actual'}, inplace=True)

# Load forecast if exists
forecast_exists = os.path.exists(forecast_path)
if forecast_exists:
    forecast = pd.read_csv(forecast_path)
    forecast['Order Date'] = pd.to_datetime(forecast['Order Date'])
    if 'Predicted Sales' in forecast.columns:
        forecast.rename(columns={'Predicted Sales': 'Forecast'}, inplace=True)

    # Determine forecast horizon
    forecast['Horizon'] = forecast['Order Date'].apply(lambda x: (x - actual['Order Date'].max()).days + 1)
else:
    forecast = None

# ----------------- FORECAST SELECTION -----------------
if forecast_exists:
    st.subheader("Select Forecast Horizon")
    horizon_option = st.selectbox(
        "Choose forecast length:",
        options=["Full 1-Year Forecast", "Next 30 Days Forecast"]
    )

    if horizon_option == "Next 30 Days Forecast":
        forecast_selected = forecast[forecast['Horizon'] <= 30]
    else:
        forecast_selected = forecast.copy()
else:
    forecast_selected = None

# ----------------- KPIs -----------------
st.subheader("Key Metrics")
total_actual = actual['Actual'].sum()
st.metric("💰 Total Sales (Actual)", f"${total_actual:,.0f}")

if forecast_selected is not None and not forecast_selected.empty:
    last_forecast = forecast_selected['Forecast'].iloc[-1]
    avg_forecast = forecast_selected['Forecast'].mean()
    st.metric("📈 Last Forecasted Sales", f"${last_forecast:,.0f}")
    st.metric("📊 Average Forecasted Sales", f"${avg_forecast:,.0f}")

# ----------------- SALES TREND CHART -----------------
st.subheader("Sales Trend")

if forecast_selected is not None and not forecast_selected.empty:
    combined = pd.concat([actual[['Order Date','Actual']], forecast_selected[['Order Date','Forecast']]], axis=0)
    combined = combined.sort_values('Order Date')
    y_cols = ['Actual', 'Forecast']
else:
    combined = actual.copy()
    y_cols = ['Actual']

fig_line = px.line(
    combined,
    x='Order Date',
    y=y_cols,
    title="Historical and Forecasted Sales",
    labels={"value": "Sales", "Order Date": "Date"}
)

if 'Forecast' in combined.columns:
    fig_line.update_traces(line=dict(color='blue'), selector=dict(name='Actual'))
    fig_line.update_traces(line=dict(color='red', dash='dash'), selector=dict(name='Forecast'))

st.plotly_chart(fig_line, use_container_width=True)

# ----------------- HISTORICAL BREAKDOWNS -----------------
if 'Category' in actual.columns:
    st.subheader("Sales by Category")
    category_sales = actual.groupby('Category')['Actual'].sum().reset_index()
    fig_cat = px.pie(category_sales, names='Category', values='Actual')
    st.plotly_chart(fig_cat, use_container_width=True)

if 'Region' in actual.columns:
    st.subheader("Sales by Region")
    region_sales = actual.groupby('Region')['Actual'].sum().reset_index()
    fig_region = px.bar(region_sales, x='Region', y='Actual', title="Sales by Region")
    st.plotly_chart(fig_region, use_container_width=True)

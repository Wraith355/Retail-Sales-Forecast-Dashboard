# Retail Sales Forecasting Dashboard 📈📉📊⏰

This project is a **time series forecasting solution** for retail sales data. It predicts daily sales using an **XGBoost regression model** and visualizes historical sales along with forecasted values using a **Streamlit dashboard**. 

The dashboard allows users to explore historical trends, view key sales metrics, and see forecasts for the next 30 days or full 1-year horizon.

---

## Features

- Preprocesses daily sales data and performs feature engineering:
  - Date-based features: day, month, year, day of week
  - Lag features: 1-day, 7-day, 30-day sales
  - Rolling averages: 7-day and 30-day
- Trains an **XGBoost model** to forecast sales
- Generates **1-year or 30-day forecast** dynamically
- Interactive **Streamlit dashboard** for visualization
- KPIs: total sales, last forecasted sales, average forecasted sales
- Optional breakdowns by **Category** and **Region**

---

## Getting Started

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>

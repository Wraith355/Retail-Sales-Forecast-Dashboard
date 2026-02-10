import pandas as pd
import numpy as np
import joblib
import os
from datetime import timedelta

# CONFIGURATION 
PROCESSED_PATH = "data/processed/daily_sales.csv"
MODEL_PATH = "models/xgb_sales_forecast.pkl"
FORECAST_PATH = "data/processed/sales_forecast.csv"
FORECAST_DAYS = 365   # Forecast horizon (1 year)

def forecast_next_year():
    # --- Load model ---
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Please train xgb_sales_forecast.pkl first.")

    model = joblib.load(MODEL_PATH)

    # --- Load processed daily sales ---
    if not os.path.exists(PROCESSED_PATH):
        raise FileNotFoundError("Processed daily sales file not found. Run preprocessing first.")

    df = pd.read_csv(PROCESSED_PATH)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df = df.sort_values('Order Date')

    # --- Feature engineering ---
    df['Day'] = df['Order Date'].dt.day
    df['Month'] = df['Order Date'].dt.month
    df['Year'] = df['Order Date'].dt.year
    df['DayOfWeek'] = df['Order Date'].dt.dayofweek
    df['Lag_7'] = df['Sales'].shift(7)
    df['Lag_30'] = df['Sales'].shift(30)
    df = df.dropna().reset_index(drop=True)

    # --- Forecast preparation ---
    features = ['Day', 'Month', 'Year', 'DayOfWeek', 'Lag_7', 'Lag_30']
    last_known_date = df['Order Date'].max()
    forecast_df = df.copy()

    print(f"📆 Starting forecast from {last_known_date.date()} for {FORECAST_DAYS} days...")

    # --- Iteratively predict each day ---
    for i in range(1, FORECAST_DAYS + 1):
        new_date = last_known_date + timedelta(days=i)
        last_week = forecast_df.tail(7)['Sales'].tolist()
        last_month = forecast_df.tail(30)['Sales'].tolist()

        # Build feature row for the next day
        new_row = {
            'Order Date': new_date,
            'Day': new_date.day,
            'Month': new_date.month,
            'Year': new_date.year,
            'DayOfWeek': new_date.dayofweek,
            'Sales_Lag_1': last_week[-1] if len(last_week) >= 1 else np.nan,
            'Sales_Lag_7': last_week[-7] if len(last_week) >= 7 else np.nan,
            'Sales_Lag_30': last_month[-30] if len(last_month) >= 30 else np.nan,
            'RollingMean_7': np.mean(last_week[-7:]) if len(last_week) >= 7 else np.nan,
            'RollingMean_30': np.mean(last_month[-30:]) if len(last_month) >= 30 else np.nan
        }

        features = [
            'Day', 'Month', 'Year', 'DayOfWeek',
            'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_30',
            'RollingMean_7', 'RollingMean_30'
        ]

        X_new = pd.DataFrame([new_row])[features]

        pred = model.predict(X_new)[0]
        new_row['Sales'] = pred
        forecast_df = pd.concat([forecast_df, pd.DataFrame([new_row])], ignore_index=True)

    # --- Extract only forecast portion ---
    forecast_part = forecast_df.tail(FORECAST_DAYS)[['Order Date', 'Sales']]
    forecast_part.rename(columns={'Sales': 'Forecast'}, inplace=True)

    # --- Save forecast ---
    os.makedirs(os.path.dirname(FORECAST_PATH), exist_ok=True)
    forecast_part.to_csv(FORECAST_PATH, index=False)
    print(f"✅ Forecast saved to {FORECAST_PATH}")
    print(f"📈 Generated {FORECAST_DAYS} days of forecast up to {forecast_part['Order Date'].max().date()}")

# ============== RUN SCRIPT ==============
if __name__ == "__main__":
    forecast_next_year()

# def forecast_next_days(input_csv="data/processed/daily_sales.csv",
#                        model_path="models/xgboost_sales_model.pkl",
#                        output_csv="data/processed/sales_forecast.csv",
#                        days=365):
#     if not os.path.exists(input_csv) or not os.path.exists(model_path):
#         print("Required files not found. Make sure daily_sales.csv and xgboost model exist.")
#         return
    
#     df = pd.read_csv(input_csv)
#     df['Order Date'] = pd.to_datetime(df['Order Date'])
    
#     # Check correct sales column
#     sales_col = 'Sales' if 'Sales' in df.columns else 'Actual'
    
#     last_date = df['Order Date'].max()
#     model = joblib.load(model_path)

#     preds = []
#     sales_series = df[sales_col].copy()

#     for i in range(days):
#         new_date = last_date + pd.Timedelta(days=i+1)
#         features = {
#             'Day': new_date.day,
#             'Month': new_date.month,
#             'Year': new_date.year,
#             'DayOfWeek': new_date.dayofweek,
#             'Lag_7': sales_series.iloc[-7],
#             'Lag_30': sales_series.iloc[-30]
#         }
#         X_new = pd.DataFrame([features])
#         pred = model.predict(X_new)[0]
#         preds.append({'Order Date': new_date, 'Predicted Sales': pred})
        
#         # Correct pandas 2.x way to append a single value
#         sales_series = pd.concat([sales_series, pd.Series([pred])], ignore_index=True)

#     forecast_df = pd.DataFrame(preds)
#     forecast_df.to_csv(output_csv, index=False)
#     print(f"✅ Forecast saved to {output_csv}")

# if __name__ == "__main__":
#     forecast_next_days()

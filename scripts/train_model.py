import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

# Load processed data
df = pd.read_csv("data/processed/daily_sales.csv")
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Feature engineering
df['Day'] = df['Order Date'].dt.day
df['Month'] = df['Order Date'].dt.month
df['Year'] = df['Order Date'].dt.year
df['DayOfWeek'] = df['Order Date'].dt.dayofweek

# Lag and rolling features
df['Sales_Lag_1'] = df['Sales'].shift(1)
df['Sales_Lag_7'] = df['Sales'].shift(7)
df['Sales_Lag_30'] = df['Sales'].shift(30)
df['RollingMean_7'] = df['Sales'].shift(1).rolling(window=7).mean()
df['RollingMean_30'] = df['Sales'].shift(1).rolling(window=30).mean()

df = df.dropna().reset_index(drop=True)

features = [
    'Day', 'Month', 'Year', 'DayOfWeek',
    'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_30',
    'RollingMean_7', 'RollingMean_30'
]

X = df[features]
y = df['Sales']

# Split train-test
# Instead of hardcoded date split
# split_date = df['Order Date'].iloc[int(len(df) * 0.8)]  # 80% train, 20% test
split_index = int(len(df) * 0.8)
split_date = df['Order Date'].iloc[split_index]
train = df[df['Order Date'] <= split_date]
test = df[df['Order Date'] > split_date]

# train = df[df['Order Date'] < '2018-01-01']
# test = df[df['Order Date'] >= '2018-01-01']

X_train, y_train = train[features], train['Sales']
X_test, y_test = test[features], test['Sales']

# Train model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Test RMSE: {rmse:.2f}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/xgb_sales_forecast.pkl")
print("✅ Model saved at: models/xgb_sales_forecast.pkl")
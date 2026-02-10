import pandas as pd
import os

def prepare_data(input_path, output_path):
    sales = pd.read_excel(input_path)
    sales['Order Date'] = pd.to_datetime(sales['Order Date'])
    daily_sales = sales.groupby('Order Date')['Sales'].sum().reset_index()
    daily_sales = daily_sales.sort_values('Order Date')
    daily_sales.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    prepare_data("data/raw/Superstore_Sales_Records.xlsx", "data/processed/daily_sales.csv")

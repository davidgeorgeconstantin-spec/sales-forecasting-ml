import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import datetime, timedelta
import os

os.makedirs("output", exist_ok=True)

def generate_sales_data(months=36):
    dates = pd.date_range(start="2022-01-01", periods=months, freq="MS")
    base = 10000
    trend = np.linspace(0, 3000, months)
    seasonality = 2000 * np.sin(np.arange(months) * 2 * np.pi / 12)
    noise = np.random.normal(0, 800, months)
    sales = base + trend + seasonality + noise
    return pd.DataFrame({"date": dates, "sales": sales.round(0)})

def create_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["lag_1"] = df["sales"].shift(1)
    df["lag_12"] = df["sales"].shift(12)
    df["rolling_3"] = df["sales"].rolling(3).mean()
    return df.dropna()

def run_pipeline():
    print("=== Sales Forecasting Pipeline ===\n")
    raw = generate_sales_data()
    df = create_features(raw)
    
    features = ["month", "lag_1", "lag_12", "rolling_3"]
    X = df[features]
    y = df["sales"]
    
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        results.append({"model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2)})
        print(f"{name} → MAE: {mae:.2f} | RMSE: {rmse:.2f}")
    
    pd.DataFrame(results).to_csv("output/model_comparison.csv", index=False)
    raw.to_csv("output/historical_sales.csv", index=False)
    print("\nPipeline completed. Results in /output")

if __name__ == "__main__":
    run_pipeline()

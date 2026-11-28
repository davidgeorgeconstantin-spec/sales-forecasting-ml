# Sales Forecasting ML Pipeline

**Business Question:** How can we forecast next-month sales with reasonable accuracy using historical patterns?

## Architecture
1. Data generation / loading
2. Feature engineering (lags, rolling means, seasonality)
3. Train/test split
4. Model training (Linear Regression + Random Forest baseline)
5. Evaluation (MAE, RMSE)
6. Future predictions

## Skills Demonstrated
- End-to-end ML pipeline
- Feature engineering for time series
- Model evaluation and comparison
- Reproducible workflow

## Run
```bash
pip install -r requirements.txt
python pipeline.py
```

Outputs saved in `/output`.

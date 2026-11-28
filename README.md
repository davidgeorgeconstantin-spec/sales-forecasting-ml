# Sales Forecasting ML Pipeline

**Business Question:** How can we forecast next-month sales with reasonable accuracy using historical patterns?

![Pipeline Overview](https://via.placeholder.com/800x300/1a1a2e/a78bfa?text=Sales+Forecasting+Pipeline)

## Architecture
1. Data generation / loading
2. Feature engineering (lags, rolling means, seasonality)
3. Train/test split
4. Model training (Linear Regression + Random Forest baseline)
5. Evaluation (MAE, RMSE)
6. Future predictions

## Screenshots

### Model Comparison Results
![Model Results](https://via.placeholder.com/700x250/0f0f23/34d399?text=Model+Comparison+MAE+%2F+RMSE)

### Historical Sales Data
![Historical](https://via.placeholder.com/800x350/0f0f23/fbbf24?text=Historical+Sales+with+Trend)

> Rulează `python pipeline.py` și adaugă capturi din output-ul consolei sau din grafice generate.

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

# Retail Sales Forecasting with LSTM

Time-series forecasting project that learns from historical daily sales and predicts the next several days. It includes date aggregation, chronological train/validation/test splits, scaling fitted only on training data, LSTM training, evaluation and Streamlit forecasting.

## Data
Prepare a CSV at `data/daily_sales.csv` with columns:
```csv
date,sales
2024-01-01,1250.50
2024-01-02,1320.00
```
Use your own sales history or an appropriately licensed retail dataset (for example, the M5 Forecasting dataset, aggregated to daily sales). Dataset is not included.

## Run
```bash
pip install -r requirements.txt
python -m src.train --data data/daily_sales.csv --lookback 30 --horizon 7
streamlit run app.py
```
The script reports MAE and RMSE on a held-out chronological test segment. No forecast quality is asserted before running against your data.

## Method
Daily aggregation -> chronological split -> train-only MinMax scaling -> sliding windows -> LSTM -> inverse scaling -> evaluation.

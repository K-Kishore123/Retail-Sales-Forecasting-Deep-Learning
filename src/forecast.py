"""Generate the next horizon of sales forecasts from recent daily values."""
import json,joblib,numpy as np,pandas as pd,tensorflow as tf
def forecast(values,model_path="models/retail_sales_lstm.keras"):
 cfg=json.load(open("models/config.json",encoding="utf-8")); scaler=joblib.load("models/sales_scaler.joblib")
 arr=np.asarray(values,dtype=float).reshape(-1,1)
 if len(arr)<cfg["lookback"]: raise ValueError(f"Need at least {cfg['lookback']} recent daily values.")
 x=scaler.transform(arr[-cfg["lookback"]:]).reshape(1,cfg["lookback"],1)
 pred=tf.keras.models.load_model(model_path).predict(x,verbose=0).reshape(-1,1)
 return scaler.inverse_transform(pred).ravel()
def main():
 import argparse
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/daily_sales.csv"); a=p.parse_args()
 df=pd.read_csv(a.data,parse_dates=["date"]).groupby("date",as_index=False).sales.sum().sort_values("date")
 print(pd.DataFrame({"forecast_day":range(1,len(forecast(df.sales))+1),"predicted_sales":forecast(df.sales)}).to_string(index=False))
if __name__=="__main__": main()

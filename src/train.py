"""Train an LSTM on a univariate daily sales time series."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd,tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error

def windows(values,lookback,horizon):
 X=[]; y=[]
 for i in range(lookback,len(values)-horizon+1):
  X.append(values[i-lookback:i,0]); y.append(values[i:i+horizon,0])
 return np.asarray(X),np.asarray(y)

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/daily_sales.csv"); p.add_argument("--lookback",type=int,default=30); p.add_argument("--horizon",type=int,default=7); p.add_argument("--epochs",type=int,default=30); a=p.parse_args()
 df=pd.read_csv(a.data,parse_dates=["date"])
 if not {"date","sales"}.issubset(df.columns): raise SystemExit("CSV requires date,sales columns.")
 df=df.groupby("date",as_index=False).sales.sum().sort_values("date")
 values=df.sales.astype(float).to_numpy().reshape(-1,1)
 if len(values)<a.lookback+a.horizon+20: raise SystemExit("Not enough daily observations for requested lookback/horizon.")
 split=int(len(values)*.8); scaler=MinMaxScaler().fit(values[:split])
 scaled=scaler.transform(values)
 X,y=windows(scaled,a.lookback,a.horizon)
 cut=max(1,int(len(X)*.8)); Xtr,ytr=X[:cut],y[:cut]; Xte,yte=X[cut:],y[cut:]
 if len(Xte)==0: raise SystemExit("Insufficient test windows; provide more history.")
 model=tf.keras.Sequential([tf.keras.layers.Input((a.lookback,1)),tf.keras.layers.LSTM(64),tf.keras.layers.Dropout(.2),tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dense(a.horizon)])
 model.compile(optimizer="adam",loss="mse",metrics=["mae"])
 model.fit(Xtr,ytr,validation_split=.15,epochs=a.epochs,batch_size=32,callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)],verbose=1)
 pred=model.predict(Xte,verbose=0)
 actual=scaler.inverse_transform(yte.reshape(-1,1)).ravel(); forecast=scaler.inverse_transform(pred.reshape(-1,1)).ravel()
 print({"MAE":float(mean_absolute_error(actual,forecast)),"RMSE":float(mean_squared_error(actual,forecast)**.5)})
 out=Path("models"); out.mkdir(exist_ok=True); model.save(out/"retail_sales_lstm.keras"); joblib.dump(scaler,out/"sales_scaler.joblib")
 (out/"config.json").write_text(json.dumps({"lookback":a.lookback,"horizon":a.horizon,"last_date":str(df.date.max().date())}))
if __name__=="__main__": main()

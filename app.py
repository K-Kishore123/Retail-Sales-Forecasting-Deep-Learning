"""Streamlit UI to upload a daily sales CSV and view the next-week forecast."""
import pandas as pd,streamlit as st
from src.forecast import forecast
st.set_page_config(page_title="Retail Sales Forecast",page_icon="📈")
st.title("Retail Sales Forecasting")
st.write("Upload a CSV containing date and sales columns.")
f=st.file_uploader("Daily sales CSV",type=["csv"])
if f:
 df=pd.read_csv(f,parse_dates=["date"]).groupby("date",as_index=False).sales.sum().sort_values("date")
 st.line_chart(df.set_index("date").sales)
 if st.button("Forecast next horizon"):
  try:
   y=forecast(df.sales)
   dates=pd.date_range(df.date.max()+pd.Timedelta(days=1),periods=len(y))
   result=pd.DataFrame({"date":dates,"predicted_sales":y}).set_index("date")
   st.dataframe(result); st.line_chart(result)
  except Exception as e: st.error(str(e))
else: st.info("Train the model first using the README instructions.")

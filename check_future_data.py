import pandas as pd
import numpy as np

df = pd.read_csv("dataset/future_aqi_dataset.csv")

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Total cities:", df["city"].nunique())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== TARGET STATISTICS ==========")
print(df["Future_AQI"].describe())

print("\n========== CURRENT VS FUTURE AQI ==========")
print(df[["AQI", "Future_AQI"]].corr())

print("\n========== FORECAST INTERVALS ==========")
print(df["Forecast_Days"].value_counts().sort_index())

print("\n========== RECORDS PER CITY ==========")
print(df["city"].value_counts().describe())

print("\n========== SAMPLE RECORDS ==========")
print(df.head(10).to_string(index=False))

print("\n========== COMPLETED ==========")
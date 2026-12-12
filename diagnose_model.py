
import pandas as pd
import numpy as np

df = pd.read_csv("dataset/aqi_features.csv")

print("\n========== DATASET INFORMATION ==========")

print("Shape:", df.shape)

print("\nAQI Statistics:")
print(df["AQI"].describe())

print("\nAQI Distribution:")
print(df["AQI"].value_counts(bins=10).sort_index())

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\n========== CITY DISTRIBUTION ==========")

print(df["city"].value_counts().head(20))

print("\n========== PREVIOUS AQI CHECK ==========")

print("Previous AQI missing:",
      df["Previous_AQI"].isnull().sum())

print("\n========== DATE RANGE ==========")

print("Start:", df["Date"].min())

print("End:", df["Date"].max())

print("\n========== AQI CORRELATION ==========")

print(
    df[["AQI", "Previous_AQI",
        "Temperature_C", "Humidity_%",
        "Wind_Speed_kmh"]].corr()
)

print("\nDIAGNOSIS COMPLETED!")

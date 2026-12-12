import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("dataset/aqi_features.csv")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["Date", "city", "AQI"])

df = df.sort_values(["city", "Date"]).copy()

# ==========================================
# 2. CREATE HISTORICAL FEATURES
# ==========================================

grouped = df.groupby("city", sort=False)

# Previous AQI observations
df["Previous_AQI_1"] = grouped["AQI"].shift(1)
df["Previous_AQI_2"] = grouped["AQI"].shift(2)
df["Previous_AQI_3"] = grouped["AQI"].shift(3)

# Previous pollutant observations
for pollutant in ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]:
    df[f"Previous_{pollutant}"] = grouped[pollutant].shift(1)

# ==========================================
# 3. CREATE FUTURE TARGET
# ==========================================

df["Future_AQI"] = grouped["AQI"].shift(-1)

df["Future_Date"] = grouped["Date"].shift(-1)

df["Forecast_Days"] = (
    df["Future_Date"] - df["Date"]
).dt.days

# ==========================================
# 4. FILTER FORECAST RECORDS
# ==========================================

future_data = df[
    (df["Forecast_Days"] >= 1) &
    (df["Forecast_Days"] <= 7)
].copy()

# ==========================================
# 5. SAVE DATASET
# ==========================================

future_data.to_csv(
    "dataset/future_aqi_dataset.csv",
    index=False
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== IMPROVED FUTURE DATASET ==========")

print("Total original records:", len(df))
print("Future records:", len(future_data))
print("Available cities:", future_data["city"].nunique())

print("\nForecast intervals:")
print(future_data["Forecast_Days"].value_counts().sort_index())

print("\nCurrent vs Future AQI correlation:")
print(future_data[["AQI", "Future_AQI"]].corr())

print("\nFuture AQI statistics:")
print(future_data["Future_AQI"].describe())

print("\nSaved successfully!")

print("\n========== COMPLETED ==========")
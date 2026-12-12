import pandas as pd
import numpy as np

# Load cleaned dataset
df = pd.read_csv("dataset/aqi_cleaned.csv")

df["last_update"] = pd.to_datetime(df["last_update"])
df["Date"] = df["last_update"].dt.date

# 1. Create pollutant features
pollutants = df.pivot_table(
    index=["city", "Date"],
    columns="pollutant_id",
    values="pollutant_avg",
    aggfunc="mean"
).reset_index()

pollutants.columns.name = None

# 2. Aggregate city-wise information
metadata = df.groupby(
    ["city", "Date"],
    as_index=False
).agg({
    "AQI": "mean",
    "Temperature_C": "mean",
    "Humidity_%": "mean",
    "Wind_Speed_kmh": "mean",
    "latitude": "mean",
    "longitude": "mean",
    "Season": "first"
})

# 3. Merge datasets
data = pd.merge(
    pollutants,
    metadata,
    on=["city", "Date"],
    how="inner"
)

data["Date"] = pd.to_datetime(data["Date"])

# 4. Date features
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day
data["Day_of_Week"] = data["Date"].dt.dayofweek

# 5. Sort records
data = data.sort_values(["city", "Date"])

# 6. Previous AQI
data["Previous_AQI"] = data.groupby(
    "city"
)["AQI"].shift(1)


# ==========================================
# 10. CHECK PREVIOUS AQI RELATIONSHIP
# ==========================================

data["Previous_Date"] = data.groupby("city")["Date"].shift(1)

data["Days_Gap"] = (
    data["Date"] - data["Previous_Date"]
).dt.days

print("\n========== PREVIOUS AQI DIAGNOSIS ==========")

print("\nDays Gap Statistics:")
print(data["Days_Gap"].describe())

print("\nDays Gap Distribution:")
print(data["Days_Gap"].value_counts().sort_index().head(15))

print("\nAQI Correlation:")
print(data[["AQI", "Previous_AQI", "Days_Gap"]].corr())

print("\nSample Records:")
print(
    data[[
        "city",
        "Date",
        "AQI",
        "Previous_AQI",
        "Days_Gap"
    ]].head(20).to_string(index=False)
)


# ==========================================
# AQI FEATURE ANALYSIS
# ==========================================

df = pd.read_csv("dataset/aqi_features.csv")

print("\n========== POLLUTANT DATA ANALYSIS ==========")

pollutants = [
    "PM2.5", "PM10", "NO2",
    "SO2", "CO", "OZONE", "NH3"
]

for col in pollutants:
    if col in df.columns:
        print(f"\n{col}")
        print("Available values:", df[col].notna().sum())
        print("Correlation with AQI:", df[col].corr(df["AQI"]))

print("\n========== WEATHER CORRELATION ==========")

weather = [
    "Temperature_C",
    "Humidity_%",
    "Wind_Speed_kmh"
]

for col in weather:
    print(col, ":", df[col].corr(df["AQI"]))

print("\n========== COMPLETED ==========")


# ==========================================
# POLLUTANT AVAILABILITY ANALYSIS
# ==========================================

df = pd.read_csv("dataset/aqi_features.csv")

pollutants = [
    "PM2.5", "PM10", "NO2",
    "SO2", "CO", "OZONE", "NH3"
]

print("\n========== POLLUTANT AVAILABILITY ==========")

# Count available pollutants in each record
df["Available_Pollutants"] = df[pollutants].notna().sum(axis=1)

print("\nRecords by Number of Available Pollutants:")
print(df["Available_Pollutants"].value_counts().sort_index())

# Records with at least one pollutant
print("\nRecords with at least one pollutant:")
print((df["Available_Pollutants"] >= 1).sum())

# Records with at least three pollutants
print("\nRecords with at least three pollutants:")
print((df["Available_Pollutants"] >= 3).sum())

# Records with all seven pollutants
print("\nRecords with all seven pollutants:")
print((df["Available_Pollutants"] == 7).sum())

# Records with no pollutant values
print("\nRecords with no pollutant values:")
print((df["Available_Pollutants"] == 0).sum())

print("\n========== ANALYSIS COMPLETED ==========")


# 7. Previous PM2.5
if "PM2.5" in data.columns:
    data["Previous_PM25"] = data.groupby(
        "city"
    )["PM2.5"].shift(1)

# 8. Save
data.to_csv(
    "dataset/aqi_features.csv",
    index=False
)

# 9. Summary
print("\n========== FINAL FEATURE ENGINEERING ==========")

print("Dataset Shape:", data.shape)

print("\nTotal Cities:", data["city"].nunique())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nAQI Statistics:")
print(data["AQI"].describe())

print("\nSaved: dataset/aqi_features.csv")

print("\nCompleted Successfully!")
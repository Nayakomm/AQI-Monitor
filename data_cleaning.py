import pandas as pd
import numpy as np

# ==========================================
# STEP 4: DATA CLEANING AND PREPROCESSING
# ==========================================

# 1. Load dataset

df = pd.read_csv("dataset/aqi_dataset.csv")

print("Original Dataset Shape:", df.shape)


# 2. Convert date column into datetime

df["last_update"] = pd.to_datetime(
    df["last_update"],
    errors="coerce"
)

# Remove records with invalid dates

df = df.dropna(subset=["last_update"])


# 3. Check missing values

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


# 4. Handle missing pollutant values

print("\nMissing pollutant records before cleaning:")

print(df["pollutant_avg"].isnull().sum())

df = df.dropna(
    subset=[
        "pollutant_min",
        "pollutant_max",
        "pollutant_avg"
    ]
)

print(
    "Missing pollutant records after cleaning:",
    df["pollutant_avg"].isnull().sum()
)


# 5. Remove duplicate records

print("\nDuplicate records before cleaning:")

print(df.duplicated().sum())

df = df.drop_duplicates()

print(
    "Duplicate records after cleaning:",
    df.duplicated().sum()
)


# 6. Check invalid AQI values

print("\n========== AQI VALIDATION ==========")

print("Minimum AQI:", df["AQI"].min())
print("Maximum AQI:", df["AQI"].max())

# Standard Indian AQI scale is 0 to 500

df = df[
    df["AQI"].between(0, 500)
]


# 7. Identify future-dated records

reference_date = pd.Timestamp("2026-12-11 23:59:59")

future_data = df[
    df["last_update"] > reference_date
].copy()

historical_data = df[
    df["last_update"] <= reference_date
].copy()

print("\n========== DATE VALIDATION ==========")

print("Future-dated records:", len(future_data))
print("Historical records:", len(historical_data))


# Save future records separately for investigation

future_data.to_csv(
    "dataset/future_records_review.csv",
    index=False
)


# 8. Sort historical data by date

historical_data = historical_data.sort_values(
    by=["city", "last_update"]
)


# 9. Save cleaned historical dataset

historical_data.to_csv(
    "dataset/aqi_cleaned.csv",
    index=False
)


# 10. Final dataset information

print("\n========== FINAL DATASET ==========")

print("Final Shape:", historical_data.shape)

print("\nRemaining Missing Values:")

print(historical_data.isnull().sum())

print("\nTotal Cities:")

print(historical_data["city"].nunique())

print("\nDate Range:")

print(historical_data["last_update"].min())

print(historical_data["last_update"].max())

print("\n========== DATA CLEANING COMPLETED ==========")
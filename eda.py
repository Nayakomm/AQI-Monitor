# ==========================================
# AQI PREDICTION PROJECT
# STEP 3: EXPLORATORY DATA ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/aqi_dataset.csv")

# Convert date column
df["last_update"] = pd.to_datetime(df["last_update"])

# Set visualization style
sns.set_style("whitegrid")


# 1. AQI DISTRIBUTION

plt.figure(figsize=(10, 5))

sns.histplot(
    df["AQI"].dropna(),
    bins=30,
    kde=True
)

plt.title("Distribution of AQI Values")
plt.xlabel("AQI")
plt.ylabel("Frequency")

plt.savefig("aqi_distribution.png")
plt.show()


# 2. AQI CATEGORY DISTRIBUTION

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="AQI_Bucket",
    order=df["AQI_Bucket"].value_counts().index
)

plt.title("AQI Category Distribution")
plt.xlabel("AQI Category")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("aqi_categories.png")
plt.show()


# 3. TOP 10 CITIES BY AVERAGE AQI

city_aqi = (
    df.groupby("city")["AQI"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

city_aqi.plot(kind="bar")

plt.title("Top 10 Cities by Average AQI")
plt.xlabel("City")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("top_cities_aqi.png")
plt.show()


# 4. POLLUTANT DISTRIBUTION

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="pollutant_id",
    order=df["pollutant_id"].value_counts().index
)

plt.title("Pollutant Record Distribution")
plt.xlabel("Pollutant")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("pollutant_distribution.png")
plt.show()


# 5. CORRELATION ANALYSIS

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(14, 9))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("correlation_heatmap.png")
plt.show()


# 6. DATASET SUMMARY

print("\n========== EDA SUMMARY ==========")

print("Total Records:", len(df))

print("Total Cities:", df["city"].nunique())

print("\nAQI Statistics:")

print(df["AQI"].describe())

print("\nPollutant Types:")

print(df["pollutant_id"].value_counts())

print("\nAQI Categories:")

print(df["AQI_Bucket"].value_counts())

print("\n========== EDA COMPLETED ==========")
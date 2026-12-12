import pandas as pd

# Load dataset
df = pd.read_csv("dataset/aqi_features.csv")

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(["city", "Date"])

# Calculate gaps between observations
df["Days_Gap"] = df.groupby("city")["Date"].diff().dt.days

print("\n========== FUTURE PREDICTION DATA ANALYSIS ==========")

print("\nTotal Records:", len(df))
print("Total Cities:", df["city"].nunique())

print("\nObservation Gap Analysis:")

print("1-day gaps:", (df["Days_Gap"] == 1).sum())
print("Gaps within 3 days:", (df["Days_Gap"] <= 3).sum())
print("Gaps within 7 days:", (df["Days_Gap"] <= 7).sum())
print("Gaps within 30 days:", (df["Days_Gap"] <= 30).sum())

print("\nAverage Days Gap:")
print(df["Days_Gap"].mean())

print("\nMedian Days Gap:")
print(df["Days_Gap"].median())

print("\n========== COMPLETED ==========")
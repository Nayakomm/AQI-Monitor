import pandas as pd

# Load engineered dataset
df = pd.read_csv("dataset/aqi_features.csv")

print("\n========== FEATURE DATASET ==========")

print("Dataset Shape:", df.shape)

print("\nAvailable Columns:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nAQI Statistics:")
print(df["AQI"].describe())

print("\nFeature Dataset Successfully Verified!")
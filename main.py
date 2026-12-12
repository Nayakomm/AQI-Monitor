
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/aqi_dataset.csv")

# Display first five rows
print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# Dataset shape
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# Dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Date range
df["last_update"] = pd.to_datetime(df["last_update"])

print("\n========== DATE RANGE ==========")
print("Starting Date:", df["last_update"].min())
print("Ending Date:", df["last_update"].max())

# Unique cities
print("\n========== TOTAL CITIES ==========")
print(df["city"].nunique())

print("\n========== PROJECT DATA LOADED SUCCESSFULLY ==========")
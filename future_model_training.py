import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/future_aqi_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["Future_Date"] = pd.to_datetime(df["Future_Date"])

df = df.sort_values("Date").copy()

print("\n========== FUTURE AQI MODEL ==========")
print("Total Records:", len(df))
print("Total Cities:", df["city"].nunique())


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["Day_of_Week"] = df["Date"].dt.dayofweek

numeric_features = [
    "AQI",
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "OZONE",
    "NH3",
    "Temperature_C",
    "Humidity_%",
    "Wind_Speed_kmh",
    "Days_Gap",
    "Year",
    "Month",
    "Day",
    "Day_of_Week"
]

categorical_features = [
    "city",
    "Season"
]

features = numeric_features + categorical_features

target = "Future_AQI"

# Remove records without target
df = df.dropna(subset=[target]).copy()


# ==========================================
# 3. CHRONOLOGICAL TRAIN TEST SPLIT
# ==========================================

unique_dates = np.sort(df["Date"].unique())

split_index = int(len(unique_dates) * 0.80)

test_start_date = unique_dates[split_index]

# Test data starts at the selected date
test_data = df[df["Date"] >= test_start_date].copy()

# Training targets must also occur before test period.
# This prevents future target leakage across the split.
train_data = df[
    (df["Date"] < test_start_date) &
    (df["Future_Date"] < test_start_date)
].copy()

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("\n========== DATA SPLIT ==========")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Test Start Date:", test_start_date)


# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}


# ==========================================
# 6. MEAN BASELINE
# ==========================================

baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\nMean Baseline MAE:", round(baseline_mae, 2))


# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

results = []
trained_models = {}

for name, algorithm in models.items():

    print(f"\nTraining: {name}")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "dataset/future_model_comparison.csv",
    index=False
)


# ==========================================
# 9. SELECT BEST MODEL
# ==========================================

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

best_predictions = best_model.predict(X_test)

best_mae = mean_absolute_error(
    y_test,
    best_predictions
)

best_rmse = np.sqrt(
    mean_squared_error(y_test, best_predictions)
)

best_r2 = r2_score(y_test, best_predictions)

print("\n========== BEST FUTURE MODEL ==========")
print("Best Model:", best_name)
print("MAE:", round(best_mae, 2))
print("RMSE:", round(best_rmse, 2))
print("R2 Score:", round(best_r2, 4))

if best_mae < baseline_mae:
    print("Model beats Mean Baseline.")
else:
    print("Model does not beat Mean Baseline.")


# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    "dataset/future_aqi_model.pkl"
)


# ==========================================
# 11. SAVE PREDICTIONS
# ==========================================

prediction_results = pd.DataFrame({
    "Actual_AQI": y_test.values,
    "Predicted_AQI": best_predictions,
    "City": test_data["city"].values,
    "Date": test_data["Date"].values,
    "Future_Date": test_data["Future_Date"].values
})

prediction_results.to_csv(
    "dataset/future_aqi_predictions.csv",
    index=False
)

print("\nFuture prediction model saved successfully!")

print("\nGenerated Files:")
print("1. future_model_comparison.csv")
print("2. future_aqi_model.pkl")
print("3. future_aqi_predictions.csv")

print("\n========== COMPLETED ==========")
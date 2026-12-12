
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

df = pd.read_csv("dataset/aqi_features.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", df.shape)

print("Total Cities:", df["city"].nunique())


# ==========================================
# 2. DATA PREPARATION
# ==========================================

df = df.dropna(subset=["AQI"])

df = df.sort_values(
    ["Date", "city"]
).reset_index(drop=True)


# Selected input features

features = [
    "city",
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Temperature_C",
    "Humidity_%",
    "Wind_Speed_kmh",
    "latitude",
    "longitude",
    "Season"
]

X = df[features]

y = df["AQI"]


# ==========================================
# 3. CHRONOLOGICAL TRAIN TEST SPLIT
# ==========================================

dates = np.sort(df["Date"].unique())

split_index = int(len(dates) * 0.8)

split_date = dates[split_index]

train_mask = df["Date"] < split_date

test_mask = df["Date"] >= split_date

X_train = X.loc[train_mask]

X_test = X.loc[test_mask]

y_train = y.loc[train_mask]

y_test = y.loc[test_mask]


print("\n========== DATA SPLIT ==========")

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Test Start Date:", split_date)


# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_features = [
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Temperature_C",
    "Humidity_%",
    "Wind_Speed_kmh",
    "latitude",
    "longitude"
]

categorical_features = [
    "city",
    "Season"
]


numeric_transformer = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])


categorical_transformer = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

results = []

trained_models = {}

predictions_store = {}

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    predictions_store[name] = predictions

    print("MAE:", round(mae, 2))

    print("RMSE:", round(rmse, 2))

    print("R2 Score:", round(r2, 4))


# ==========================================
# 7. MEAN BASELINE
# ==========================================

baseline = DummyRegressor(
    strategy="mean"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

results.append({
    "Model": "Mean Baseline",
    "MAE": baseline_mae,
    "RMSE": baseline_rmse,
    "R2 Score": baseline_r2
})


# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    "dataset/model_comparison.csv",
    index=False
)


# ==========================================
# 9. SELECT BEST MODEL
# ==========================================

ml_results = results_df[
    results_df["Model"] != "Mean Baseline"
]

best_model_name = ml_results.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_predictions = predictions_store[
    best_model_name
]


joblib.dump(
    best_model,
    "dataset/best_aqi_model.pkl"
)


print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print("Best MAE:", round(
    ml_results.iloc[0]["MAE"], 2
))

print("Best RMSE:", round(
    ml_results.iloc[0]["RMSE"], 2
))

print("Best R2:", round(
    ml_results.iloc[0]["R2 Score"], 4
))


if ml_results.iloc[0]["MAE"] < baseline_mae:

    print("\nML model beats Mean Baseline.")

else:

    print("\nWarning: ML model does not beat Mean Baseline.")


print("\nBest Model Saved Successfully!")


# ==========================================
# 10. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual AQI")

plt.ylabel("Predicted AQI")

plt.title(
    f"Actual vs Predicted AQI - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    "dataset/actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. SAVE PREDICTION RESULTS
# ==========================================

prediction_results = pd.DataFrame({
    "Actual_AQI": y_test.values,
    "Predicted_AQI": best_predictions
})

prediction_results.to_csv(
    "dataset/prediction_results.csv",
    index=False
)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========================================")

print("AQI MODEL TRAINING COMPLETED!")

print("Best Algorithm:", best_model_name)

print("Mean Baseline MAE:", round(baseline_mae, 2))

print("Best Model MAE:", round(
    ml_results.iloc[0]["MAE"], 2
))

print("Best Model R2:", round(
    ml_results.iloc[0]["R2 Score"], 4
))

print("\nGenerated Files:")

print("1. model_comparison.csv")

print("2. best_aqi_model.pkl")

print("3. actual_vs_predicted.png")

print("4. prediction_results.csv")

print("\n========================================")

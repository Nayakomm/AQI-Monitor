import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/aqi_features.csv")

pollutants = [
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "OZONE",
    "NH3"
]

# Keep records with all seven pollutant values
data = df.dropna(subset=pollutants + ["AQI"]).copy()

print("\n========== AQI ESTIMATION DATASET ==========")
print("Total records:", len(data))
print("Total cities:", data["city"].nunique())


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

X = data[pollutants]
y = data["AQI"]


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}


# ==========================================
# 5. BASELINE MODEL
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
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining: {name}")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "dataset/estimation_model_comparison.csv",
    index=False
)


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

best_predictions = best_model.predict(X_test)

best_mae = mean_absolute_error(y_test, best_predictions)

best_rmse = np.sqrt(
    mean_squared_error(y_test, best_predictions)
)

best_r2 = r2_score(y_test, best_predictions)

print("\n========== BEST ESTIMATION MODEL ==========")
print("Best Model:", best_name)
print("MAE:", round(best_mae, 2))
print("RMSE:", round(best_rmse, 2))
print("R2 Score:", round(best_r2, 4))

if best_mae < baseline_mae:
    print("Result: Model beats the Mean Baseline.")
else:
    print("Result: Model does not beat the Mean Baseline.")


# ==========================================
# 9. SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    "dataset/aqi_estimation_model.pkl"
)

print("\nEstimation model saved successfully!")


# ==========================================
# 10. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, best_predictions)

plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")

plt.title("AQI Estimation: Actual vs Predicted")

plt.savefig(
    "dataset/aqi_estimation_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 11. SAVE PREDICTIONS
# ==========================================

prediction_results = pd.DataFrame({
    "Actual_AQI": y_test.values,
    "Predicted_AQI": best_predictions
})

prediction_results.to_csv(
    "dataset/aqi_estimation_predictions.csv",
    index=False
)

print("\nAll estimation files generated successfully!")
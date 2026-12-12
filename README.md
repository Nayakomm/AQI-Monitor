# 🌍 AQI MONITOR

### AI-Powered Air Quality Intelligence & Prediction System

An interactive Machine Learning application designed to analyze air pollution, estimate Air Quality Index (AQI), visualize pollutant patterns, and explore experimental future AQI predictions across Indian cities.

---

## 📌 Project Overview

AQI MONITOR is a Machine Learning-based web application built using Python and Streamlit.

The application analyzes historical air quality data and provides insights into pollution levels across different cities.

It uses Machine Learning algorithms to estimate AQI based on pollutant concentrations and environmental parameters.

The system also includes an experimental future AQI prediction module that estimates the AQI of the next available observation within a 1–7 day interval.

---

## 🎯 Project Objectives

- Analyze historical air quality data.
- Estimate AQI using Machine Learning.
- Explore future AQI trends.
- Compare air pollution across Indian cities.
- Visualize pollutant concentrations.
- Identify pollution patterns and trends.
- Provide an interactive dashboard for air quality analysis.

---

## 🚀 Features

### 1. Home Dashboard

- Total records and cities.
- Average AQI.
- Historical AQI trends.
- Monthly AQI analysis.
- AQI category distribution.
- Top 10 polluted cities.
- Pollutant analysis.

### 2. AQI Estimation

- Estimate AQI using pollutant values.
- Machine Learning prediction.
- AQI gauge visualization.
- Air quality recommendations.
- Downloadable prediction report.

### 3. Future AQI Prediction

- Experimental future AQI estimation.
- City-based prediction.
- Pollutant-based input.
- Future AQI visualization.
- Prediction recommendations.

**Note:** Future predictions are experimental estimates of the next available observation within 1–7 days. They are not guaranteed daily forecasts.

### 4. City Analysis

- City-wise AQI analysis.
- Historical AQI trends.
- Pollutant concentration analysis.
- Date filtering.
- Downloadable city reports.

### 5. AQI Analytics

- Interactive AQI analysis.
- AQI distribution.
- City comparison.
- Pollutant averages.
- Data filtering.
- CSV downloads.

### 6. Model Performance

- Machine Learning model comparison.
- MAE evaluation.
- RMSE evaluation.
- R² score analysis.

### 7. About Project

- Project information.
- Technology stack.
- Machine Learning methodology.

---

## 🧠 Machine Learning Algorithms

The project explores the following algorithms:

- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- Dummy Regressor (baseline comparison)

The best-performing model is selected based on evaluation metrics.

### Evaluation Metrics

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- R² Score – Coefficient of Determination

---

## 🛠️ Technologies Used

| Technology   | Purpose                    |
| ------------ | -------------------------- |
| Python       | Programming language       |
| Pandas       | Data processing            |
| NumPy        | Numerical calculations     |
| Scikit-learn | Machine Learning           |
| Streamlit    | Web application            |
| Plotly       | Interactive visualizations |
| Matplotlib   | Data visualization         |
| Joblib       | Model serialization        |

---

## 📂 Project Structure

```text
AQI Prediction/
│
├── app.py
├── main.py
├── data_cleaning.py
├── feature_engineering.py
├── create_future_dataset.py
├── train_future_model.py
├── check_future_data.py
│
├── dataset/
│   ├── aqi_dataset.csv
│   ├── aqi_cleaned.csv
│   ├── aqi_features.csv
│   ├── future_aqi_dataset.csv
│   ├── aqi_estimation_model.pkl
│   ├── future_aqi_model.pkl
│   ├── future_model_comparison.csv
│   └── future_aqi_predictions.csv
│
└── README.md
```

---

## 📊 Dataset Information

The project uses an AQI dataset downloaded from Kaggle.

The dataset contains air quality observations for multiple cities.

### Important Features

- City
- Date
- AQI
- PM2.5
- PM10
- NO2
- SO2
- CO
- OZONE
- NH3
- Temperature
- Humidity
- Wind Speed
- Latitude
- Longitude
- Season

Dataset statistics currently available:

- Total historical records: 4,788
- Total cities: 268
- Future prediction records: 752

Dataset statistics may change when the dataset is updated or cleaned.

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open Project Folder

```bash
cd AQI-Prediction
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy scikit-learn streamlit plotly matplotlib joblib
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🔄 Data Processing Pipeline

```text
Raw Kaggle Dataset
       |
       v
Data Cleaning
       |
       v
Feature Engineering
       |
       v
AQI Estimation Model
       |
       v
Future Dataset Creation
       |
       v
Future AQI Model Training
       |
       v
Streamlit Dashboard
```

---

## 📈 Model Performance

The project evaluates its models using standard regression metrics.

Future AQI prediction is currently experimental and has limited predictive performance.

Users should not treat experimental estimates as official air quality forecasts.

---

## ⚠️ Limitations

- Dataset coverage varies between cities.
- Some pollutant measurements may be missing.
- Historical observations may be irregularly spaced.
- Future AQI predictions are experimental.
- Model performance depends on dataset quality and availability.
- Predictions should not replace official air quality monitoring information.

---

## 🔮 Future Improvements

- Integrate real-time AQI APIs.
- Improve historical data quality.
- Collect more frequent observations.
- Improve future prediction accuracy.
- Explore time-series forecasting models.
- Add interactive geographical AQI maps.
- Deploy the application online.
- Add automated dataset updates.

---

## 👨‍💻 Author

**Omm Shree Nayak**

Machine Learning Project

---

## 📜 Disclaimer

This project is developed for educational and analytical purposes.

The predictions are generated using Machine Learning models and should not be considered official environmental measurements or guaranteed forecasts.

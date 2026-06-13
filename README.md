# 🚦 Traffic Demand Forecasting

An AI-powered traffic demand forecasting platform built for large-scale urban mobility analytics. This project predicts future traffic demand using spatiotemporal machine learning and ensemble regression models based on road characteristics, weather conditions, location, and time-based features.

## 📌 Overview

The goal of this project is to forecast normalized traffic demand for different locations and time intervals using tabular data. Instead of relying on computer vision or CCTV feeds, the system analyzes structured datasets containing information such as:

* 🗺️ Geohash (location)
* 🕒 Time and day
* 🛣️ Road type
* 🚗 Number of lanes
* 🚚 Large vehicle permissions
* 🏛️ Nearby landmarks
* 🌦️ Weather conditions
* 🌡️ Temperature

The output is a predicted **`demand`** value for each record, making it suitable for intelligent traffic planning, congestion analysis, and smart city applications.

---

# ✨ Features

* Advanced feature engineering pipeline
* Multiple machine learning models

  * LightGBM
  * XGBoost
  * CatBoost
  * Random Forest
  * Histogram Gradient Boosting
* Weighted ensemble prediction
* Automated training pipeline
* Exploratory Data Analysis (EDA)
* Hyperparameter tuning utilities
* Interactive Streamlit dashboard
* Prediction and submission generation
* Modular, production-ready project structure

---

# 📂 Project Structure

```
.
├── data/
├── artifacts/
├── logs/
├── notebooks/
├── src/
│   ├── dashboard/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── optimization/
│   ├── training/
│   ├── tuning/
│   └── utils/
├── tests/
├── train.py
├── predict.py
├── tune.py
├── run_eda.py
├── config.yaml
└── requirements.txt
```

---

# ⚙️ Installation

## 1. Clone the repository

```bash
git clone https://github.com/your-username/Traffic-Demand-Forecasting.git
cd Traffic-Demand-Forecasting
```

## 2. Create a virtual environment

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📊 Dataset

Place the competition files inside the dataset directory:

```
dataset/
├── train.csv
├── test.csv
└── sample_submission.csv
```

If these files are unavailable, the project may generate fallback data for local development.

---

# 🚀 Running the Project

## Exploratory Data Analysis

```bash
python run_eda.py
```

Generates dataset statistics and exploratory reports.

---

## Train Models

```bash
python train.py
```

This performs:

* Feature engineering
* Model training
* Ensemble creation
* Artifact generation
* Model persistence

Saved models are stored in:

```
models/
```

---

## Generate Predictions

```bash
python predict.py
```

Produces:

```
submissions/submission.csv
```

containing:

```
Index,demand
```

---

## Hyperparameter Tuning

```bash
python tune.py
```

Runs tuning experiments and stores optimized configurations.

---

## Launch Interactive Dashboard

```bash
streamlit run src/dashboard/app.py
```

The dashboard provides:

* Dataset overview
* Model insights
* Prediction visualization
* Experiment summaries
* Forecast analytics

---

# 📁 Output Files

After execution, the project generates:

```
artifacts/
logs/
data/profiles/
models/
oof/
params/
submissions/submission.csv
```

---

# 🧠 Machine Learning Pipeline

```
Raw CSV Files
        │
        ▼
 Data Loading
        │
        ▼
 Feature Engineering
        │
        ▼
 Model Training
        │
        ├── LightGBM
        ├── XGBoost
        ├── CatBoost
        ├── Random Forest
        └── HistGradientBoosting
                │
                ▼
      Weighted Ensemble
                │
                ▼
      Demand Prediction
                │
                ▼
    submission.csv Output
```

---

# 🛠️ Technology Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* LightGBM
* XGBoost
* CatBoost
* Streamlit
* Matplotlib
* Plotly

---

# 🎯 Use Cases

* Smart city traffic management
* Urban mobility analytics
* Congestion forecasting
* Infrastructure planning
* Transportation research
* Demand prediction for road networks
* AI-driven traffic optimization

---

# 📝 License

This project is released under the MIT License. See the `LICENSE` file for details.

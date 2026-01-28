# 🌍 AQI Forecasting Project

A comprehensive Air Quality Index (AQI) forecasting system using machine learning to predict air quality, pollutant levels, and AQI categories for Delhi NCR region.

## 📋 Project Overview

This project implements three complementary machine learning models:

1. **⏰ LSTM Time-Series Forecaster** - Predicts AQI for the next 24-48 hours using historical patterns
2. **🔬 Pollutant Multi-Output Regression** - Simultaneously predicts PM2.5 and PM10 levels based on weather conditions
3. **📊 AQI Category Classifier** - Classifies air quality into categories (Good, Moderate, Poor, Very Poor, Severe, Hazardous) using meteorological data

## 🎯 Features

- ✅ End-to-end data preprocessing pipeline
- ✅ Three trained machine learning models with comprehensive evaluation
- ✅ Visualization of model performance and predictions
- ✅ FastAPI web interface for real-time predictions
- ✅ RESTful API endpoints for all models
- ✅ Modern, responsive web UI

## 📊 Model Performance

### LSTM AQI Forecaster
- **RMSE**: 74.13 (AQI units)
- **MAE**: 64.01 (AQI units)
- **Forecast Horizon**: 24 hours
- Provides hour-by-hour AQI predictions with consistent accuracy

### Pollutant Regression Models

**Random Forest Model**:
- **PM2.5 RMSE**: 26.09 μg/m³ (R² = 0.141)
- **PM10 RMSE**: 51.81 μg/m³ (R² = 0.113)

**Gradient Boosting Model**:
- Alternative ensemble approach with comparable performance

### AQI Category Classifier

**Random Forest Classifier**:
- **Accuracy**: 45.9%
- **F1-Score**: 0.450
- Best performance on "Severe" and "Poor" categories

**XGBoost Classifier**:
- Alternative gradient boosting approach
- Strong feature importance insights

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to project directory**
```bash
cd "c:\Users\sharvik\Desktop\VsCode\AQI project"
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download dataset** (if not already available)
```bash
python download_dataset.py
```

## 📖 Usage

### Run Data Preprocessing
```bash
python data_preprocessing.py
```

This will:
- Load and clean the dataset
- Create temporal and lag features
- Prepare data for all three models
- Save preprocessed data to `processed_data/`

### Train Models

**Train LSTM Forecaster**:
```bash
python model_lstm_forecaster.py
```

**Train Pollutant Regression**:
```bash
python model_pollutant_regression.py
```

**Train AQI Classifier**:
```bash
python model_aqi_classifier.py
```

All trained models will be saved to the `models/` directory, and results/visualizations to the `results/` directory.

### Make Predictions

Use the prediction script to test the trained models:
```bash
python predict.py
```

### Run Web Interface

Start the FastAPI web server:
```bash
uvicorn app:app --reload
```

Then open your browser to: **http://localhost:8000**

You can also access:
- **API Documentation**: http://localhost:8000/docs
- **Alternative API Docs**: http://localhost:8000/redoc

## 📁 Project Structure

```
AQI project/
├── data/                              # Raw dataset files
├── processed_data/                    # Preprocessed data for models
├── models/                            # Trained model files
│   ├── lstm_aqi_model.h5
│   ├── pollutant_random_forest_model.pkl
│   ├── aqi_classifier_random_forest_model.pkl
│   └── ...
├── results/                           # Model evaluation results & plots
│   ├── lstm_metrics.json
│   ├── lstm_predictions.png
│   ├── regression_predictions.png
│   └── ...
├── static/                            # Web UI files
│   └── index.html
├── data_preprocessing.py              # Data preprocessing pipeline
├── model_lstm_forecaster.py           # LSTM time-series model
├── model_pollutant_regression.py      # Multi-output regression
├── model_aqi_classifier.py            # AQI category classifier
├── predict.py                         # Sample prediction script
├── app.py                             # FastAPI web application
├── download_dataset.py                # Dataset download utility
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## 🔧 API Endpoints

### LSTM Forecasting
```http
POST /predict/lstm
Content-Type: application/json

{
  "sequence": [[pm25, pm10, no2, so2, co, o3, temp, humidity, ...], ...]
}
```

### Pollutant Prediction
```http
POST /predict/pollutants
Content-Type: application/json

{
  "temperature": 25.5,
  "humidity": 60.0,
  "wind_speed": 5.2,
  ...
}
```

### AQI Category Classification
```http
POST /predict/category
Content-Type: application/json

{
  "temperature": 25.5,
  "humidity": 60.0,
  "wind_speed": 5.2,
  ...
}
```

## 📈 Dataset

**Source**: [Delhi Pollution AQI Dataset](https://www.kaggle.com/datasets/vishardmehta/delhi-pollution-aqi-dataset)

The dataset includes:
- Pollutant concentrations (PM2.5, PM10, NO2, SO2, CO, O3)
- Meteorological data (Temperature, Humidity, Wind Speed, etc.)
- Temporal information (Date, Time)
- AQI values and categories

## 🛠️ Technologies Used

- **Deep Learning**: TensorFlow/Keras (LSTM networks)
- **Machine Learning**: scikit-learn, XGBoost
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Web Framework**: FastAPI
- **API Server**: Uvicorn

## 📝 Model Details

### LSTM Architecture
- Stacked LSTM layers (128 → 64 units)
- Dropout regularization (0.2, 0.2, 0.1)
- Dense output layer for 24-hour horizon
- Adam optimizer with learning rate scheduling

### Ensemble Methods
- Random Forest (100-200 estimators)
- Gradient Boosting (100-200 estimators)
- Multi-output regression for simultaneous predictions
- Class balancing for imbalanced categories

## 🎨 Visualizations

The project generates comprehensive visualizations:
- Training history plots
- Prediction vs actual comparisons
- Forecast accuracy by hour
- Confusion matrices for classification
- Feature importance charts
- Residual analysis plots

All visualizations are saved in the `results/` directory.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- Dataset provided by Kaggle user vishardmehta
- Delhi Pollution Control Committee for data collection
- Central Pollution Control Board (CPCB) India

---

**Made with ❤️ for cleaner air quality predictions**

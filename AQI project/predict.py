"""
Sample Prediction Script

Demonstrates how to use the trained models for making predictions.
"""

import numpy as np
import joblib
from pathlib import Path
from tensorflow import keras

def load_models():
    """Load all trained models."""
    print("=" * 60)
    print("LOADING TRAINED MODELS")
    print("=" * 60)
    
    models_path = Path('models')
    
    models = {}
    
    # Load LSTM model
    try:
        models['lstm'] = keras.models.load_model(models_path / 'lstm_aqi_model.h5', compile=False)
        print("[OK] LSTM Forecaster loaded")
    except Exception as e:
        print(f"[X] Failed to load LSTM model: {e}")
    
    # Load Regression model
    try:
        models['regression'] = joblib.load(models_path / 'pollutant_random_forest_model.pkl')
        print("[OK] Pollutant Regression model loaded")
    except Exception as e:
        print(f"[X] Failed to load Regression model: {e}")
    
    # Load Classifier model
    try:
        models['classifier'] = joblib.load(models_path / 'aqi_classifier_random_forest_model.pkl')
        print("[OK] AQI Classifier loaded")
    except Exception as e:
        print(f"[X] Failed to load Classifier model: {e}")
    
    # Load label encoder for classification
    try:
        models['label_encoder'] = joblib.load(Path('processed_data') / 'label_encoder.pkl')
        print("[OK] Label Encoder loaded")
    except Exception as e:
        print(f"[X] Failed to load Label Encoder: {e}")
    
    return models

def predict_lstm_forecast(model, sequence_data):
    """
    Predict AQI for next 24 hours using LSTM.
    
    Args:
        model: Trained LSTM model
        sequence_data: numpy array of shape (sequence_length, n_features)
                      representing historical data
    
    Returns:
        Array of predicted AQI values for next 24 hours
    """
    print("\n" + "=" * 60)
    print("LSTM AQI FORECAST")
    print("=" * 60)
    
    # Reshape for LSTM: (1, sequence_length, n_features)
    X = sequence_data.reshape(1, sequence_data.shape[0], sequence_data.shape[1])
    
    # Make prediction
    predictions = model.predict(X, verbose=0)
    
    print(f"\nInput sequence shape: {sequence_data.shape}")
    print(f"Forecast horizon: {predictions.shape[1]} hours")
    print(f"\nPredicted AQI for next 24 hours:")
    
    for hour, aqi in enumerate(predictions[0], 1):
        category = get_aqi_category(aqi)
        print(f"  Hour +{hour:2d}: {aqi:.1f} ({category})")
    
    return predictions[0]

def predict_pollutants(model, weather_data):
    """
    Predict PM2.5 and PM10 levels from weather conditions.
    
    Args:
        model: Trained regression model
        weather_data: numpy array of shape (n_features,) with weather parameters
    
    Returns:
        Array with [PM2.5, PM10] predictions
    """
    print("\n" + "=" * 60)
    print("POLLUTANT PREDICTION")
    print("=" * 60)
    
    # Reshape for prediction
    X = weather_data.reshape(1, -1)
    
    # Make prediction
    predictions = model.predict(X)
    
    pm25, pm10 = predictions[0]
    
    print(f"\nInput features: {weather_data.shape[0]}")
    print(f"\nPredicted Pollutant Levels:")
    print(f"  PM2.5: {pm25:.2f} µg/m³")
    print(f"  PM10:  {pm10:.2f} µg/m³")
    
    return predictions[0]

def predict_aqi_category(model, label_encoder, weather_data):
    """
    Classify AQI category from weather conditions.
    
    Args:
        model: Trained classifier model
        label_encoder: LabelEncoder for category names
        weather_data: numpy array of shape (n_features,) with weather parameters
    
    Returns:
        Predicted AQI category name
    """
    print("\n" + "=" * 60)
    print("AQI CATEGORY CLASSIFICATION")
    print("=" * 60)
    
    # Reshape for prediction
    X = weather_data.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(X)
    prediction_proba = model.predict_proba(X)
    
    # Get category name
    category = label_encoder.inverse_transform(prediction)[0]
    
    print(f"\nInput features: {weather_data.shape[0]}")
    print(f"\nPredicted AQI Category: {category}")
    print(f"\nClass Probabilities:")
    
    for idx, prob in enumerate(prediction_proba[0]):
        class_name = label_encoder.inverse_transform([idx])[0]
        print(f"  {class_name:15s}: {prob:.3f}")
    
    return category

def get_aqi_category(aqi):
    """Convert AQI value to category."""
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 200:
        return "Poor"
    elif aqi <= 300:
        return "Very Poor"
    elif aqi <= 400:
        return "Severe"
    else:
        return "Hazardous"

def create_sample_data():
    """Create sample data for demonstration."""
    print("\n" + "=" * 60)
    print("CREATING SAMPLE DATA")
    print("=" * 60)
    
    # Sample LSTM sequence (24 hours of historical data)
    # Features: [PM2.5, PM10, NO2, SO2, CO, O3, Temp, Humidity, Wind_Speed, ...]
    # This is dummy data - replace with actual preprocessed data in production
    sequence_length = 24
    n_features = 10  # Adjust based on your actual feature count
    
    lstm_sequence = np.random.randn(sequence_length, n_features) * 10 + 100
    print(f"[OK] Created LSTM sequence: {lstm_sequence.shape}")
    
    # Sample weather data for regression and classification
    # Features should match those used during training
    n_weather_features = 8  # Adjust based on your actual feature count
    
    weather_data = np.random.randn(n_weather_features) * 5 + 20
    print(f"[OK] Created weather data: {weather_data.shape}")
    
    return lstm_sequence, weather_data

def main():
    """Main prediction demonstration."""
    print("\n" + "=" * 70)
    print(" " * 15 + "AQI FORECASTING - PREDICTION DEMO")
    print("=" * 70)
    
    # Load models
    models = load_models()
    
    if not models:
        print("\n[ERROR] No models loaded. Please train the models first.")
        return
    
    # Create sample data
    # NOTE: In production, replace this with actual preprocessed data
    lstm_sequence, weather_data = create_sample_data()
    
    # Make predictions
    if 'lstm' in models:
        try:
            lstm_forecast = predict_lstm_forecast(models['lstm'], lstm_sequence)
        except Exception as e:
            print(f"\n[ERROR] LSTM prediction failed: {e}")
    
    if 'regression' in models:
        try:
            pollutant_levels = predict_pollutants(models['regression'], weather_data)
        except Exception as e:
            print(f"\n[ERROR] Regression prediction failed: {e}")
    
    if 'classifier' in models and 'label_encoder' in models:
        try:
            aqi_category = predict_aqi_category(
                models['classifier'], 
                models['label_encoder'], 
                weather_data
            )
        except Exception as e:
            print(f"\n[ERROR] Classification prediction failed: {e}")
    
    print("\n" + "=" * 70)
    print("[SUCCESS] PREDICTION DEMO COMPLETE!")
    print("=" * 70)
    print("\nNOTE: This demo uses random sample data.")
    print("For real predictions, load your preprocessed data from processed_data/")
    print("\nTo use with real data:")
    print("  1. Load test data: X_test = np.load('processed_data/lstm_X_test.npy')")
    print("  2. Select a sample: sequence = X_test[0]")
    print("  3. Make prediction: predict_lstm_forecast(model, sequence)")

if __name__ == "__main__":
    main()

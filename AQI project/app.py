"""
FastAPI Web Application for AQI Forecasting

Provides REST API endpoints for all three ML models:
- LSTM AQI Forecasting
- Pollutant Multi-Output Regression
- AQI Category Classification
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List
import numpy as np
import joblib
from pathlib import Path
from tensorflow import keras
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="AQI Forecasting API",
    description="Air Quality Index forecasting and prediction API",
    version="1.0.0"
)

# Serve static files
static_path = Path("static")
static_path.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global models dictionary
models = {}

# ============================================================================
# Pydantic Models for Request/Response
# ============================================================================

class LSTMInput(BaseModel):
    """Input for LSTM forecasting."""
    sequence: List[List[float]] = Field(
        ..., 
        description="Time series sequence data (sequence_length x n_features)",
        example=[[100.5, 150.2, 30.1, 15.5, 1.2, 45.3, 25.6, 65.2, 5.1, 1013.2]]
    )

class LSTMOutput(BaseModel):
    """Output from LSTM forecasting."""
    forecast: List[float] = Field(..., description="Predicted AQI for next 24 hours")
    forecast_horizon: int = Field(..., description="Number of hours forecasted")

class WeatherInput(BaseModel):
    """Input for pollutant regression and classification."""
    temperature: float = Field(..., example=25.5)
    humidity: float = Field(..., example=60.0)
    wind_speed: float = Field(..., example=5.2)
    pressure: float = Field(..., example=1013.2)
    # Add more features as needed based on your model
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array."""
        return np.array([
            self.temperature,
            self.humidity,
            self.wind_speed,
            self.pressure
        ])

class PollutantOutput(BaseModel):
    """Output from pollutant regression."""
    pm25: float = Field(..., description="Predicted PM2.5 level (µg/m³)")
    pm10: float = Field(..., description="Predicted PM10 level (µg/m³)")

class CategoryOutput(BaseModel):
    """Output from AQI classification."""
    category: str = Field(..., description="Predicted AQI category")
    probabilities: dict = Field(..., description="Class probabilities")

class HealthMessage(BaseModel):
    """Health information for AQI levels."""
    message: str

# ============================================================================
# Startup Event - Load Models
# ============================================================================

@app.on_event("startup")
async def load_models():
    """Load all trained models on startup."""
    print("Loading models...")
    
    models_path = Path('models')
    processed_path = Path('processed_data')
    
    try:
        # Load LSTM model
        models['lstm'] = keras.models.load_model(models_path / 'lstm_aqi_model.h5')
        print("[OK] LSTM model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load LSTM model: {e}")
    
    try:
        # Load Regression model (Random Forest)
        models['regression'] = joblib.load(models_path / 'pollutant_random_forest_model.pkl')
        print("[OK] Regression model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load Regression model: {e}")
    
    try:
        # Load Classifier model (Random Forest)
        models['classifier'] = joblib.load(models_path / 'aqi_classifier_random_forest_model.pkl')
        print("[OK] Classifier model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load Classifier model: {e}")
    
    try:
        # Load Label Encoder
        models['label_encoder'] = joblib.load(processed_path / 'label_encoder.pkl')
        print("[OK] Label encoder loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load Label encoder: {e}")
    
    print(f"Models loaded: {len(models)}")

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface."""
    static_file = Path("static/index.html")
    if static_file.exists():
        return FileResponse(static_file)
    else:
        return """
        <html>
            <head><title>AQI Forecasting API</title></head>
            <body>
                <h1>AQI Forecasting API</h1>
                <p>API is running. Visit <a href="/docs">/docs</a> for API documentation.</p>
            </body>
        </html>
        """

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "available_models": list(models.keys())
    }

@app.post("/api/predict/lstm", response_model=LSTMOutput)
async def predict_lstm(input_data: LSTMInput):
    """
    Predict AQI for next 24-48 hours using LSTM model.
    
    Requires a sequence of historical data as input.
    """
    if 'lstm' not in models:
        raise HTTPException(status_code=503, detail="LSTM model not loaded")
    
    try:
        # Convert to numpy array and reshape
        sequence = np.array(input_data.sequence)
        X = sequence.reshape(1, sequence.shape[0], sequence.shape[1])
        
        # Make prediction
        predictions = models['lstm'].predict(X, verbose=0)
        forecast = predictions[0].tolist()
        
        return LSTMOutput(
            forecast=forecast,
            forecast_horizon=len(forecast)
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.post("/api/predict/pollutants", response_model=PollutantOutput)
async def predict_pollutants(input_data: WeatherInput):
    """
    Predict PM2.5 and PM10 levels from weather conditions.
    """
    if 'regression' not in models:
        raise HTTPException(status_code=503, detail="Regression model not loaded")
    
    try:
        # Convert to numpy array and reshape
        X = input_data.to_array().reshape(1, -1)
        
        # Make prediction
        predictions = models['regression'].predict(X)
        pm25, pm10 = predictions[0]
        
        return PollutantOutput(
            pm25=float(pm25),
            pm10=float(pm10)
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.post("/api/predict/category", response_model=CategoryOutput)
async def predict_category(input_data: WeatherInput):
    """
    Classify AQI category from weather conditions.
    """
    if 'classifier' not in models or 'label_encoder' not in models:
        raise HTTPException(status_code=503, detail="Classifier model not loaded")
    
    try:
        # Convert to numpy array and reshape
        X = input_data.to_array().reshape(1, -1)
        
        # Make prediction
        prediction = models['classifier'].predict(X)
        prediction_proba = models['classifier'].predict_proba(X)
        
        # Get category name
        category = models['label_encoder'].inverse_transform(prediction)[0]
        
        # Get probabilities for all classes
        probabilities = {}
        for idx, prob in enumerate(prediction_proba[0]):
            class_name = models['label_encoder'].inverse_transform([idx])[0]
            probabilities[class_name] = float(prob)
        
        return CategoryOutput(
            category=category,
            probabilities=probabilities
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.get("/api/aqi/info/{aqi_value}", response_model=HealthMessage)
async def get_aqi_info(aqi_value: float):
    """
    Get health information for a given AQI value.
    """
    if aqi_value <= 50:
        category = "Good"
        message = "Air quality is satisfactory, and air pollution poses little or no risk."
    elif aqi_value <= 100:
        category = "Moderate"
        message = "Air quality is acceptable. However, there may be a risk for some people, particularly those who are unusually sensitive to air pollution."
    elif aqi_value <= 200:
        category = "Poor"
        message = "Members of sensitive groups may experience health effects. The general public is less likely to be affected."
    elif aqi_value <= 300:
        category = "Very Poor"
        message = "Some members of the general public may experience health effects; members of sensitive groups may experience more serious health effects."
    elif aqi_value <= 400:
        category = "Severe"
        message = "Health alert: The risk of health effects is increased for everyone."
    else:
        category = "Hazardous"
        message = "Health warning of emergency conditions: everyone is more likely to be affected."
    
    return HealthMessage(
        message=f"AQI {aqi_value:.0f} - {category}: {message}"
    )

# ============================================================================
# Run Application
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

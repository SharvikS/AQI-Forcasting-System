"""
LSTM Time-Series Model for AQI Forecasting

This model predicts AQI for the next 24-48 hours using historical data.
Architecture: Stacked LSTM with dropout regularization
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import json

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class LSTMAQIForecaster:
    """LSTM model for AQI time-series forecasting."""
    
    def __init__(self):
        self.model = None
        self.history = None
        self.models_path = Path('models')
        self.models_path.mkdir(exist_ok=True)
        self.results_path = Path('results')
        self.results_path.mkdir(exist_ok=True)
        
    def build_model(self, input_shape, forecast_horizon=24):
        """Build stacked LSTM architecture."""
        print("[*] Building LSTM model...")
        
        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            
            # Second LSTM layer
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            
            # Dense layers
            Dense(32, activation='relu'),
            Dropout(0.1),
            
            # Output layer
            Dense(forecast_horizon)
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        
        print(f"[SUCCESS] Model built!")
        print(f"\nModel architecture:")
        model.summary()
        
        return model
    
    def train(self, X_train, y_train, X_test, y_test, epochs=100, batch_size=32):
        """Train the LSTM model."""
        print("\n[*] Training LSTM model...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=str(self.models_path / 'lstm_best_model.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n[SUCCESS] Training complete!")
        
        # Save final model
        self.model.save(self.models_path / 'lstm_aqi_model.h5')
        print(f"Model saved to: {self.models_path / 'lstm_aqi_model.h5'}")
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance."""
        print("\n[*] Evaluating model...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics for each forecast hour
        metrics = {
            'overall': {},
            'by_hour': {}
        }
        
        # Overall metrics (average across all forecast hours)
        mse = mean_squared_error(y_test.flatten(), y_pred.flatten())
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test.flatten(), y_pred.flatten())
        r2 = r2_score(y_test.flatten(), y_pred.flatten())
        
        metrics['overall'] = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R2': float(r2)
        }
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS")
        print("="*60)
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE:  {mae:.2f}")
        print(f"R²:   {r2:.4f}")
        
        # Metrics by forecast hour
        forecast_horizon = y_test.shape[1]
        print(f"\nForecast Horizon: {forecast_horizon} hours")
        print("\nRMSE by forecast hour:")
        for hour in range(min(24, forecast_horizon)):
            hour_rmse = np.sqrt(mean_squared_error(y_test[:, hour], y_pred[:, hour]))
            metrics['by_hour'][f'hour_{hour+1}'] = float(hour_rmse)
            if hour % 6 == 0 or hour == 23:
                print(f"  Hour +{hour+1:2d}: {hour_rmse:.2f}")
        
        # Save metrics
        with open(self.results_path / 'lstm_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics, y_pred
    
    def plot_training_history(self):
        """Plot training history."""
        if self.history is None:
            print("[WARNING] No training history available")
            return
        
        print("\n[*] Plotting training history...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        ax1.plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        ax1.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss (MSE)', fontsize=12)
        ax1.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # MAE plot
        ax2.plot(self.history.history['mae'], label='Training MAE', linewidth=2)
        ax2.plot(self.history.history['val_mae'], label='Validation MAE', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.set_title('Model MAE Over Epochs', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_path / 'lstm_training_history.png', dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / 'lstm_training_history.png'}")
        plt.close()
    
    def plot_predictions(self, X_test, y_test, y_pred, n_samples=5):
        """Plot sample predictions."""
        print("\n[*] Plotting predictions...")
        
        # Select random samples
        indices = np.random.choice(len(y_test), min(n_samples, len(y_test)), replace=False)
        
        fig, axes = plt.subplots(n_samples, 1, figsize=(14, 3*n_samples))
        if n_samples == 1:
            axes = [axes]
        
        for idx, sample_idx in enumerate(indices):
            ax = axes[idx]
            
            forecast_hours = range(1, len(y_test[sample_idx]) + 1)
            
            ax.plot(forecast_hours, y_test[sample_idx], 
                   label='Actual', marker='o', linewidth=2, markersize=4)
            ax.plot(forecast_hours, y_pred[sample_idx], 
                   label='Predicted', marker='s', linewidth=2, markersize=4, alpha=0.7)
            
            ax.fill_between(forecast_hours, y_test[sample_idx], y_pred[sample_idx], 
                           alpha=0.2, color='gray')
            
            ax.set_xlabel('Forecast Hour', fontsize=11)
            ax.set_ylabel('AQI', fontsize=11)
            ax.set_title(f'Sample {idx+1}: AQI Forecast', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_path / 'lstm_predictions.png', dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / 'lstm_predictions.png'}")
        plt.close()
    
    def plot_forecast_accuracy(self, y_test, y_pred):
        """Plot forecast accuracy by hour."""
        print("\n[*] Plotting forecast accuracy...")
        
        forecast_horizon = y_test.shape[1]
        hours = range(1, min(forecast_horizon, 48) + 1)
        
        rmse_by_hour = [np.sqrt(mean_squared_error(y_test[:, h-1], y_pred[:, h-1])) 
                       for h in hours]
        mae_by_hour = [mean_absolute_error(y_test[:, h-1], y_pred[:, h-1]) 
                      for h in hours]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(hours, rmse_by_hour, marker='o', label='RMSE', linewidth=2, markersize=6)
        ax.plot(hours, mae_by_hour, marker='s', label='MAE', linewidth=2, markersize=6)
        
        ax.set_xlabel('Forecast Hour', fontsize=12)
        ax.set_ylabel('Error', fontsize=12)
        ax.set_title('Forecast Accuracy by Hour', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_path / 'lstm_forecast_accuracy.png', dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / 'lstm_forecast_accuracy.png'}")
        plt.close()

def main():
    """Main training pipeline."""
    print("="*60)
    print("LSTM AQI FORECASTER - TRAINING")
    print("="*60)
    
    # Load preprocessed data
    processed_path = Path('processed_data')
    
    print("\n[*] Loading preprocessed data...")
    try:
        X_train = np.load(processed_path / 'lstm_X_train.npy')
        X_test = np.load(processed_path / 'lstm_X_test.npy')
        y_train = np.load(processed_path / 'lstm_y_train.npy')
        y_test = np.load(processed_path / 'lstm_y_test.npy')
        
        print(f"[SUCCESS] Data loaded!")
        print(f"  X_train: {X_train.shape}")
        print(f"  X_test:  {X_test.shape}")
        print(f"  y_train: {y_train.shape}")
        print(f"  y_test:  {y_test.shape}")
        
    except FileNotFoundError:
        print("[ERROR] Preprocessed data not found!")
        print("Please run data_preprocessing.py first.")
        return
    
    # Initialize forecaster
    forecaster = LSTMAQIForecaster()
    
    # Build model
    input_shape = (X_train.shape[1], X_train.shape[2])  # (sequence_length, n_features)
    forecast_horizon = y_train.shape[1]
    forecaster.build_model(input_shape, forecast_horizon)
    
    # Train model
    forecaster.train(X_train, y_train, X_test, y_test, epochs=50, batch_size=32)
    
    # Evaluate model
    metrics, y_pred = forecaster.evaluate(X_test, y_test)
    
    # Generate plots
    forecaster.plot_training_history()
    forecaster.plot_predictions(X_test, y_test, y_pred, n_samples=5)
    forecaster.plot_forecast_accuracy(y_test, y_pred)
    
    print("\n" + "="*60)
    print("[SUCCESS] LSTM MODEL TRAINING COMPLETE!")
    print("="*60)
    print(f"\nModel saved to: models/lstm_aqi_model.h5")
    print(f"Results saved to: results/")

if __name__ == "__main__":
    main()

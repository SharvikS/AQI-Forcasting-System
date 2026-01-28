"""
Multi-Output Regression Model for Pollutant Prediction

Predicts PM2.5 and PM10 levels simultaneously based on weather conditions.
Uses ensemble methods with multi-output regression.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import json
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class PollutantRegressor:
    """Multi-output regression model for PM2.5 and PM10 prediction."""
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.model = None
        self.models_path = Path('models')
        self.models_path.mkdir(exist_ok=True)
        self.results_path = Path('results')
        self.results_path.mkdir(exist_ok=True)
        
    def build_model(self):
        """Build multi-output regression model."""
        print(f"[*] Building {self.model_type} multi-output regressor...")
        
        if self.model_type == 'random_forest':
            base_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                verbose=0
            )
        else:  # gradient_boosting
            base_model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                verbose=0
            )
        
        self.model = MultiOutputRegressor(base_model)
        print("[SUCCESS] Model built!")
        return self.model
    
    def train(self, X_train, y_train):
        """Train the regression model."""
        print("\n[*] Training multi-output regression model...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Features: {X_train.shape[1]}")
        print(f"  Targets: {y_train.shape[1]}")
        
        # Train model
        self.model.fit(X_train, y_train)
        
        print("[SUCCESS] Training complete!")
        
        # Save model
        model_filename = f'pollutant_{self.model_type}_model.pkl'
        joblib.dump(self.model, self.models_path / model_filename)
        print(f"Model saved to: {self.models_path / model_filename}")
        
        return self.model
    
    def evaluate(self, X_test, y_test, target_names=['PM2.5', 'PM10']):
        """Evaluate model performance."""
        print("\n[*] Evaluating model...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics for each target
        metrics = {}
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS")
        print("="*60)
        
        for idx, target_name in enumerate(target_names):
            y_true = y_test[:, idx]
            y_p = y_pred[:, idx]
            
            mse = mean_squared_error(y_true, y_p)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_true, y_p)
            r2 = r2_score(y_true, y_p)
            
            metrics[target_name] = {
                'MSE': float(mse),
                'RMSE': float(rmse),
                'MAE': float(mae),
                'R2': float(r2)
            }
            
            print(f"\n{target_name}:")
            print(f"  RMSE: {rmse:.2f}")
            print(f"  MAE:  {mae:.2f}")
            print(f"  R²:   {r2:.4f}")
        
        # Save metrics
        with open(self.results_path / f'regression_{self.model_type}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics, y_pred
    
    def plot_predictions(self, y_test, y_pred, target_names=['PM2.5', 'PM10']):
        """Plot actual vs predicted values."""
        print("\n[*] Plotting predictions...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        for idx, (ax, target_name) in enumerate(zip(axes, target_names)):
            y_true = y_test[:, idx]
            y_p = y_pred[:, idx]
            
            # Scatter plot
            ax.scatter(y_true, y_p, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
            
            # Perfect prediction line
            min_val = min(y_true.min(), y_p.min())
            max_val = max(y_true.max(), y_p.max())
            ax.plot([min_val, max_val], [min_val, max_val], 
                   'r--', linewidth=2, label='Perfect Prediction')
            
            # R² score
            r2 = r2_score(y_true, y_p)
            
            ax.set_xlabel(f'Actual {target_name}', fontsize=12)
            ax.set_ylabel(f'Predicted {target_name}', fontsize=12)
            ax.set_title(f'{target_name} Prediction (R² = {r2:.3f})', 
                        fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f'regression_{self.model_type}_predictions.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()
    
    def plot_residuals(self, y_test, y_pred, target_names=['PM2.5', 'PM10']):
        """Plot residual distributions."""
        print("\n[*] Plotting residuals...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for idx, target_name in enumerate(target_names):
            y_true = y_test[:, idx]
            y_p = y_pred[:, idx]
            residuals = y_true - y_p
            
            # Residuals scatter plot
            ax1 = axes[idx, 0]
            ax1.scatter(y_p, residuals, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
            ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
            ax1.set_xlabel(f'Predicted {target_name}', fontsize=11)
            ax1.set_ylabel('Residuals', fontsize=11)
            ax1.set_title(f'{target_name} - Residual Plot', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            # Residuals histogram
            ax2 = axes[idx, 1]
            ax2.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
            ax2.axvline(x=0, color='r', linestyle='--', linewidth=2)
            ax2.set_xlabel('Residuals', fontsize=11)
            ax2.set_ylabel('Frequency', fontsize=11)
            ax2.set_title(f'{target_name} - Residual Distribution', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = f'regression_{self.model_type}_residuals.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()
    
    def plot_feature_importance(self, feature_names):
        """Plot feature importance for Random Forest."""
        if self.model_type != 'random_forest':
            print("[WARNING] Feature importance only available for Random Forest")
            return
        
        print("\n[*] Plotting feature importance...")
        
        # Get feature importance from each output model
        importances_list = []
        for estimator in self.model.estimators_:
            importances_list.append(estimator.feature_importances_)
        
        # Average importance across outputs
        avg_importance = np.mean(importances_list, axis=0)
        
        # Sort by importance
        indices = np.argsort(avg_importance)[::-1]
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(avg_importance)), avg_importance[indices])
        plt.xticks(range(len(avg_importance)), 
                  [feature_names[i] for i in indices], 
                  rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title('Feature Importance for Pollutant Prediction', 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        filename = 'regression_feature_importance.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()
        
        # Print importance values
        print("\nFeature Importance:")
        for idx in indices:
            print(f"  {feature_names[idx]}: {avg_importance[idx]:.4f}")

def main():
    """Main training pipeline."""
    print("="*60)
    print("POLLUTANT MULTI-OUTPUT REGRESSION - TRAINING")
    print("="*60)
    
    # Load preprocessed data
    processed_path = Path('processed_data')
    
    print("\n[*] Loading preprocessed data...")
    try:
        X_train = np.load(processed_path / 'regression_X_train.npy')
        X_test = np.load(processed_path / 'regression_X_test.npy')
        y_train = np.load(processed_path / 'regression_y_train.npy')
        y_test = np.load(processed_path / 'regression_y_test.npy')
        
        # Load feature and target names
        feature_names = joblib.load(processed_path / 'regression_feature_names.pkl')
        target_names = joblib.load(processed_path / 'regression_target_names.pkl')
        
        print(f"[SUCCESS] Data loaded!")
        print(f"  X_train: {X_train.shape}")
        print(f"  X_test:  {X_test.shape}")
        print(f"  Features: {feature_names}")
        print(f"  Targets: {target_names}")
        
    except FileNotFoundError:
        print("[ERROR] Preprocessed data not found!")
        print("Please run data_preprocessing.py first.")
        return
    
    # Train both Random Forest and Gradient Boosting
    for model_type in ['random_forest', 'gradient_boosting']:
        print("\n" + "="*60)
        print(f"Training {model_type.upper().replace('_', ' ')} Model")
        print("="*60)
        
        # Initialize regressor
        regressor = PollutantRegressor(model_type=model_type)
        
        # Build and train model
        regressor.build_model()
        regressor.train(X_train, y_train)
        
        # Evaluate model
        metrics, y_pred = regressor.evaluate(X_test, y_test, target_names)
        
        # Generate plots
        regressor.plot_predictions(y_test, y_pred, target_names)
        regressor.plot_residuals(y_test, y_pred, target_names)
        
        if model_type == 'random_forest':
            regressor.plot_feature_importance(feature_names)
    
    print("\n" + "="*60)
    print("[SUCCESS] REGRESSION MODELS TRAINING COMPLETE!")
    print("="*60)
    print(f"\nModels saved to: models/")
    print(f"Results saved to: results/")

if __name__ == "__main__":
    main()

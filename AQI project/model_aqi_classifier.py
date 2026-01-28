"""
AQI Category Classification Model

Classifies air quality into categories (Good, Moderate, Poor, Very Poor, Severe, Hazardous)
based on meteorological data alone.
Uses Random Forest and XGBoost classifiers.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)

class AQIClassifier:
    """Classification model for AQI categories."""
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.model = None
        self.models_path = Path('models')
        self.models_path.mkdir(exist_ok=True)
        self.results_path = Path('results')
        self.results_path.mkdir(exist_ok=True)
        
    def build_model(self, n_classes):
        """Build classification model."""
        print(f"[*] Building {self.model_type} classifier...")
        
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
                verbose=0
            )
        else:  # xgboost
            self.model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
        
        print("[SUCCESS] Model built!")
        return self.model
    
    def train(self, X_train, y_train):
        """Train the classification model."""
        print("\n[*] Training classification model...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Features: {X_train.shape[1]}")
        print(f"  Classes: {len(np.unique(y_train))}")
        
        # Train model
        self.model.fit(X_train, y_train)
        
        print("[SUCCESS] Training complete!")
        
        # Save model
        model_filename = f'aqi_classifier_{self.model_type}_model.pkl'
        joblib.dump(self.model, self.models_path / model_filename)
        print(f"Model saved to: {self.models_path / model_filename}")
        
        return self.model
    
    def evaluate(self, X_test, y_test, class_names):
        """Evaluate model performance."""
        print("\n[*] Evaluating model...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted')
        
        metrics = {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'precision': float(precision),
            'recall': float(recall)
        }
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS")
        print("="*60)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        
        # Classification report
        print(f"\n{'='*60}")
        print("CLASSIFICATION REPORT")
        print("="*60)
        report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
        print(report)
        
        # Save metrics
        metrics['classification_report'] = classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        
        with open(self.results_path / f'classifier_{self.model_type}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        return metrics, y_pred
    
    def plot_confusion_matrix(self, y_test, y_pred, class_names):
        """Plot confusion matrix."""
        print("\n[*] Plotting confusion matrix...")
        
        # Compute confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Normalize
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax1, cbar_kws={'label': 'Count'})
        ax1.set_xlabel('Predicted', fontsize=12)
        ax1.set_ylabel('Actual', fontsize=12)
        ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
        
        # Normalized
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax2, vmin=0, vmax=1, cbar_kws={'label': 'Proportion'})
        ax2.set_xlabel('Predicted', fontsize=12)
        ax2.set_ylabel('Actual', fontsize=12)
        ax2.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        filename = f'classifier_{self.model_type}_confusion_matrix.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()
    
    def plot_feature_importance(self, feature_names):
        """Plot feature importance."""
        print("\n[*] Plotting feature importance...")
        
        if self.model_type == 'random_forest':
            importances = self.model.feature_importances_
        elif self.model_type == 'xgboost':
            importances = self.model.feature_importances_
        else:
            print("[WARNING] Feature importance not available for this model type")
            return
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(importances)), importances[indices], color='steelblue')
        plt.xticks(range(len(importances)), 
                  [feature_names[i] for i in indices], 
                  rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title(f'Feature Importance for AQI Classification ({self.model_type.replace("_", " ").title()})', 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        filename = f'classifier_{self.model_type}_feature_importance.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()
        
        # Print importance values
        print("\nFeature Importance:")
        for idx in indices:
            print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
    
    def plot_class_distribution(self, y_train, y_test, class_names):
        """Plot class distribution in train/test sets."""
        print("\n[*] Plotting class distribution...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Training set
        unique, counts = np.unique(y_train, return_counts=True)
        ax1.bar([class_names[i] for i in unique], counts, color='steelblue', edgecolor='black')
        ax1.set_xlabel('AQI Category', fontsize=11)
        ax1.set_ylabel('Count', fontsize=11)
        ax1.set_title('Training Set - Class Distribution', fontsize=12, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Test set
        unique, counts = np.unique(y_test, return_counts=True)
        ax2.bar([class_names[i] for i in unique], counts, color='coral', edgecolor='black')
        ax2.set_xlabel('AQI Category', fontsize=11)
        ax2.set_ylabel('Count', fontsize=11)
        ax2.set_title('Test Set - Class Distribution', fontsize=12, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = f'classifier_{self.model_type}_class_distribution.png'
        plt.savefig(self.results_path / filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Saved: {self.results_path / filename}")
        plt.close()

def main():
    """Main training pipeline."""
    print("="*60)
    print("AQI CATEGORY CLASSIFICATION - TRAINING")
    print("="*60)
    
    # Load preprocessed data
    processed_path = Path('processed_data')
    
    print("\n[*] Loading preprocessed data...")
    try:
        X_train = np.load(processed_path / 'classification_X_train.npy')
        X_test = np.load(processed_path / 'classification_X_test.npy')
        y_train = np.load(processed_path / 'classification_y_train.npy')
        y_test = np.load(processed_path / 'classification_y_test.npy')
        
        # Load feature names and label encoder
        feature_names = joblib.load(processed_path / 'classification_feature_names.pkl')
        label_encoder = joblib.load(processed_path / 'label_encoder.pkl')
        class_names = list(label_encoder.classes_)
        
        print(f"[SUCCESS] Data loaded!")
        print(f"  X_train: {X_train.shape}")
        print(f"  X_test:  {X_test.shape}")
        print(f"  Features: {feature_names}")
        print(f"  Classes: {class_names}")
        
    except FileNotFoundError:
        print("[ERROR] Preprocessed data not found!")
        print("Please run data_preprocessing.py first.")
        return
    
    # Train both Random Forest and XGBoost
    for model_type in ['random_forest', 'xgboost']:
        print("\n" + "="*60)
        print(f"Training {model_type.upper().replace('_', ' ')} Classifier")
        print("="*60)
        
        # Initialize classifier
        classifier = AQIClassifier(model_type=model_type)
        
        # Build and train model
        classifier.build_model(n_classes=len(class_names))
        classifier.train(X_train, y_train)
        
        # Evaluate model
        metrics, y_pred = classifier.evaluate(X_test, y_test, class_names)
        
        # Generate plots
        classifier.plot_confusion_matrix(y_test, y_pred, class_names)
        classifier.plot_feature_importance(feature_names)
        classifier.plot_class_distribution(y_train, y_test, class_names)
    
    print("\n" + "="*60)
    print("[SUCCESS] CLASSIFICATION MODELS TRAINING COMPLETE!")
    print("="*60)
    print(f"\nModels saved to: models/")
    print(f"Results saved to: results/")

if __name__ == "__main__":
    main()

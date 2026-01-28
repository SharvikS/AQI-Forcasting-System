"""
Data Preprocessing for AQI Forecasting Project

This script:
1. Loads the Delhi NCR pollution dataset
2. Explores and cleans the data
3. Creates features for time-series forecasting
4. Prepares data for all three ML models
5. Saves processed datasets for training
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

class AQIDataPreprocessor:
    """Preprocess AQI dataset for multiple ML models."""
    
    def __init__(self, data_path='data'):
        self.data_path = Path(data_path)
        self.processed_path = Path('processed_data')
        self.processed_path.mkdir(exist_ok=True)
        
        self.scaler_features = StandardScaler()
        self.scaler_target = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self):
        """Load the dataset from CSV file."""
        print("[*] Loading dataset...")
        
        # Find CSV file in data directory
        csv_files = list(self.data_path.glob('*.csv'))
        
        if not csv_files:
            print(f"[ERROR] No CSV files found in {self.data_path}")
            print("Creating sample dataset for testing...")
            return self.create_sample_data()
        
        # Load the first CSV file found
        data_file = csv_files[0]
        print(f"Loading: {data_file.name}")
        
        try:
            df = pd.read_csv(data_file)
            print(f"[SUCCESS] Loaded {len(df):,} rows and {len(df.columns)} columns")
            return df
        except Exception as e:
            print(f"[ERROR] Failed to load data: {e}")
            return self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data for testing when actual dataset is not available."""
        print("[*] Creating sample dataset for testing...")
        
        # Generate 30 days of hourly data
        dates = pd.date_range(start='2024-01-01', end='2024-01-30', freq='H')
        n = len(dates)
        
        # Create realistic patterns
        hour = dates.hour
        day = dates.dayofyear
        
        # Simulate PM2.5 and PM10 with seasonal and daily patterns
        pm25_base = 100 + 50 * np.sin(day * 2 * np.pi / 365)  # Seasonal
        pm25_daily = -30 * np.sin(hour * 2 * np.pi / 24)  # Daily pattern
        pm25 = pm25_base + pm25_daily + np.random.normal(0, 20, n)
        pm25 = np.clip(pm25, 10, 500)
        
        pm10 = pm25 * 1.5 + np.random.normal(0, 30, n)
        pm10 = np.clip(pm10, 20, 600)
        
        # Calculate AQI from PM2.5
        aqi = np.where(pm25 <= 30, pm25 * 50/30,
              np.where(pm25 <= 60, 50 + (pm25-30) * 50/30,
              np.where(pm25 <= 90, 100 + (pm25-60) * 100/30,
              np.where(pm25 <= 120, 200 + (pm25-90) * 100/30,
              300 + (pm25-120) * 100/60))))
        
        # AQI categories
        categories = pd.cut(aqi, 
                          bins=[0, 50, 100, 200, 300, 400, 500],
                          labels=['Good', 'Moderate', 'Poor', 'Very Poor', 'Severe', 'Hazardous'])
        
        # Weather features
        temp = 20 + 10 * np.sin(day * 2 * np.pi / 365) + np.random.normal(0, 3, n)
        humidity = 60 + 20 * np.sin(day * 2 * np.pi / 365) + np.random.normal(0, 10, n)
        humidity = np.clip(humidity, 20, 95)
        wind_speed = 5 + 3 * np.cos(hour * 2 * np.pi / 24) + np.random.normal(0, 2, n)
        wind_speed = np.clip(wind_speed, 0, 20)
        visibility = 4000 - 2000 * (pm25 / 200) + np.random.normal(0, 500, n)
        visibility = np.clip(visibility, 500, 6000)
        
        # Other pollutants
        no2 = 40 + pm25 * 0.3 + np.random.normal(0, 10, n)
        so2 = 15 + pm25 * 0.1 + np.random.normal(0, 5, n)
        co = 1.0 + pm25 * 0.01 + np.random.normal(0, 0.3, n)
        o3 = 50 + np.random.normal(0, 15, n)
        
        df = pd.DataFrame({
            'Datetime': dates,
            'PM2.5': pm25,
            'PM10': pm10,
            'NO2': no2,
            'SO2': so2,
            'CO': co,
            'O3': o3,
            'Temperature': temp,
            'Humidity': humidity,
            'Wind_Speed': wind_speed,
            'Visibility': visibility,
            'AQI': aqi,
            'AQI_Category': categories,
            'City': 'Delhi'
        })
        
        print(f"[SUCCESS] Created sample dataset with {len(df):,} rows")
        return df
    
    def explore_data(self, df):
        """Perform exploratory data analysis."""
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        
        print(f"\nDataset Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        
        print(f"\nMissing Values:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values!")
        
        # Identify numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            print(f"\nNumeric Features Summary:")
            print(df[numeric_cols].describe())
        
        return df
    
    def clean_data(self, df):
        """Clean and prepare the dataset."""
        print("\n[*] Cleaning data...")
        
        # Make a copy
        df = df.copy()
        
        # Convert datetime column if exists
        datetime_cols = ['Datetime', 'Date', 'datetime', 'date', 'timestamp']
        for col in datetime_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                df = df.set_index(col)
                break
        
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        # Remove outliers (optional - use IQR method)
        for col in numeric_cols:
            Q1 = df[col].quantile(0.01)
            Q3 = df[col].quantile(0.99)
            IQR = Q3 - Q1
            df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
        
        print(f"[SUCCESS] Cleaned data shape: {df.shape}")
        return df
    
    def create_features(self, df):
        """Create temporal and lag features."""
        print("\n[*] Creating features...")
        
        df = df.copy()
        
        # Temporal features
        if isinstance(df.index, pd.DatetimeIndex):
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['day_of_year'] = df.index.dayofyear
            df['month'] = df.index.month
            df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
        
        # Cyclical encoding for hour
        if 'hour' in df.columns:
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Check if AQI column exists
        aqi_cols = [col for col in df.columns if 'AQI' in col.upper() and 'CATEGORY' not in col.upper()]
        if aqi_cols:
            aqi_col = aqi_cols[0]
            
            # Lag features for time-series
            for lag in [1, 6, 12, 24]:
                df[f'aqi_lag_{lag}h'] = df[aqi_col].shift(lag)
            
            # Rolling statistics
            df['aqi_rolling_mean_6h'] = df[aqi_col].rolling(window=6, min_periods=1).mean()
            df['aqi_rolling_std_6h'] = df[aqi_col].rolling(window=6, min_periods=1).std()
        
        # PM2.5 lag features
        pm25_cols = [col for col in df.columns if 'PM2.5' in col or 'PM25' in col]
        if pm25_cols:
            pm25_col = pm25_cols[0]
            for lag in [1, 6, 12, 24]:
                df[f'pm25_lag_{lag}h'] = df[pm25_col].shift(lag)
        
        # Drop rows with NaN from lag features
        df = df.dropna()
        
        print(f"[SUCCESS] Created features. Final shape: {df.shape}")
        return df
    
    def prepare_timeseries_data(self, df, sequence_length=24, forecast_horizon=24):
        """Prepare data for LSTM time-series forecasting."""
        print("\n[*] Preparing time-series data for LSTM...")
        
        # Select features for forecasting
        feature_cols = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['aqi', 'pm', 'no2', 'so2', 'co', 'o3', 
                                                           'temp', 'humid', 'wind', 'visibility',
                                                           'hour_sin', 'hour_cos']):
                if 'category' not in col.lower() and df[col].dtype in [np.float64, np.int64]:
                    feature_cols.append(col)
        
        if not feature_cols:
            print("[ERROR] No suitable features found for time-series")
            return None, None, None, None
        
        data = df[feature_cols].values
        
        # Find AQI column index
        aqi_cols = [i for i, col in enumerate(feature_cols) if 'AQI' in col.upper() and 'lag' not in col.lower()]
        target_idx = aqi_cols[0] if aqi_cols else 0
        
        X, y = [], []
        for i in range(len(data) - sequence_length - forecast_horizon):
            X.append(data[i:i+sequence_length])
            y.append(data[i+sequence_length:i+sequence_length+forecast_horizon, target_idx])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"[SUCCESS] Time-series data shape: X={X.shape}, y={y.shape}")
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Save feature names
        joblib.dump(feature_cols, self.processed_path / 'lstm_feature_names.pkl')
        
        return X_train, X_test, y_train, y_test
    
    def prepare_regression_data(self, df):
        """Prepare data for multi-output regression (PM2.5 and PM10 prediction)."""
        print("\n[*] Preparing regression data...")
        
        # Weather features
        weather_features = ['Temperature', 'Humidity', 'Wind_Speed', 'Visibility']
        # Alternative column names
        alt_names = {
            'Temperature': ['temp', 'temperature'],
            'Humidity': ['humidity', 'humid'],
            'Wind_Speed': ['wind_speed', 'wind', 'windspeed'],
            'Visibility': ['visibility', 'vis']
        }
        
        # Find actual column names
        feature_cols = []
        for feature in weather_features:
            found = False
            for col in df.columns:
                if feature.lower() == col.lower() or col.lower() in [n.lower() for n in alt_names.get(feature, [])]:
                    feature_cols.append(col)
                    found = True
                    break
            if not found:
                print(f"[WARNING] Feature {feature} not found")
        
        # Target columns
        target_cols = []
        for target in ['PM2.5', 'PM10']:
            for col in df.columns:
                if target in col or target.replace('.', '') in col:
                    target_cols.append(col)
                    break
        
        if not feature_cols or not target_cols:
            print(f"[ERROR] Missing required columns. Features: {feature_cols}, Targets: {target_cols}")
            return None, None, None, None
        
        X = df[feature_cols].values
        y = df[target_cols].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler_features.fit_transform(X_train)
        X_test_scaled = self.scaler_features.transform(X_test)
        
        print(f"[SUCCESS] Regression data shape: X={X_train.shape}, y={y_train.shape}")
        
        # Save scaler and feature names
        joblib.dump(self.scaler_features, self.processed_path / 'regression_scaler.pkl')
        joblib.dump(feature_cols, self.processed_path / 'regression_feature_names.pkl')
        joblib.dump(target_cols, self.processed_path / 'regression_target_names.pkl')
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def prepare_classification_data(self, df):
        """Prepare data for AQI category classification."""
        print("\n[*] Preparing classification data...")
        
        # Weather features only
        weather_features = ['Temperature', 'Humidity', 'Wind_Speed', 'Visibility']
        feature_cols = []
        
        for feature in weather_features:
            for col in df.columns:
                if feature.lower() in col.lower():
                    feature_cols.append(col)
                    break
        
        # Find AQI category column
        category_col = None
        for col in df.columns:
            if 'category' in col.lower():
                category_col = col
                break
        
        if not category_col:
            print("[WARNING] No AQI category column found, creating from AQI values...")
            # Find AQI column
            aqi_col = None
            for col in df.columns:
                if 'AQI' in col.upper() and 'category' not in col.lower():
                    aqi_col = col
                    break
            
            if aqi_col:
                df['AQI_Category'] = pd.cut(
                    df[aqi_col],
                    bins=[0, 50, 100, 200, 300, 400, 500],
                    labels=['Good', 'Moderate', 'Poor', 'Very Poor', 'Severe', 'Hazardous']
                )
                category_col = 'AQI_Category'
        
        if not feature_cols or not category_col:
            print(f"[ERROR] Missing required columns. Features: {feature_cols}, Category: {category_col}")
            return None, None, None, None
        
        X = df[feature_cols].values
        y = self.label_encoder.fit_transform(df[category_col].astype(str))
        
        # Split data (no stratify if classes are too imbalanced)
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            # If stratified split fails due to class imbalance, use regular split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"[SUCCESS] Classification data shape: X={X_train.shape}, y={y_train.shape}")
        print(f"Classes: {list(self.label_encoder.classes_)}")
        
        # Save scaler, encoder, and feature names
        joblib.dump(scaler, self.processed_path / 'classification_scaler.pkl')
        joblib.dump(self.label_encoder, self.processed_path / 'label_encoder.pkl')
        joblib.dump(feature_cols, self.processed_path / 'classification_feature_names.pkl')
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def process_all(self):
        """Run complete preprocessing pipeline."""
        print("\n" + "="*60)
        print("AQI DATA PREPROCESSING PIPELINE")
        print("="*60)
        
        # Load data
        df = self.load_data()
        
        # Explore
        df = self.explore_data(df)
        
        # Clean
        df = self.clean_data(df)
        
        # Create features
        df = self.create_features(df)
        
        # Save cleaned dataset
        df.to_csv(self.processed_path / 'cleaned_data.csv')
        print(f"\n[*] Saved cleaned data to: {self.processed_path / 'cleaned_data.csv'}")
        
        # Prepare data for each model
        print("\n" + "="*60)
        print("PREPARING DATA FOR MODELS")
        print("="*60)
        
        # 1. Time-series data
        lstm_data = self.prepare_timeseries_data(df)
        if lstm_data[0] is not None:
            np.save(self.processed_path / 'lstm_X_train.npy', lstm_data[0])
            np.save(self.processed_path / 'lstm_X_test.npy', lstm_data[1])
            np.save(self.processed_path / 'lstm_y_train.npy', lstm_data[2])
            np.save(self.processed_path / 'lstm_y_test.npy', lstm_data[3])
        
        # 2. Regression data
        reg_data = self.prepare_regression_data(df)
        if reg_data[0] is not None:
            np.save(self.processed_path / 'regression_X_train.npy', reg_data[0])
            np.save(self.processed_path / 'regression_X_test.npy', reg_data[1])
            np.save(self.processed_path / 'regression_y_train.npy', reg_data[2])
            np.save(self.processed_path / 'regression_y_test.npy', reg_data[3])
        
        # 3. Classification data
        clf_data = self.prepare_classification_data(df)
        if clf_data[0] is not None:
            np.save(self.processed_path / 'classification_X_train.npy', clf_data[0])
            np.save(self.processed_path / 'classification_X_test.npy', clf_data[1])
            np.save(self.processed_path / 'classification_y_train.npy', clf_data[2])
            np.save(self.processed_path / 'classification_y_test.npy', clf_data[3])
        
        print("\n" + "="*60)
        print("[SUCCESS] DATA PREPROCESSING COMPLETE!")
        print("="*60)
        print(f"\nProcessed data saved to: {self.processed_path.absolute()}")

if __name__ == "__main__":
    preprocessor = AQIDataPreprocessor()
    preprocessor.process_all()

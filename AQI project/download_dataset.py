"""
Script to download the Delhi Pollution AQI dataset from Kaggle.

Instructions:
1. Install kaggle: pip install kaggle
2. Set up Kaggle API credentials:
   - Go to https://www.kaggle.com/account
   - Click 'Create New API Token'
   - Save kaggle.json to ~/.kaggle/ (Linux/Mac) or C:\\Users\\<username>\\.kaggle\\ (Windows)
3. Run this script: python download_dataset.py
"""

import os
import zipfile
from pathlib import Path

def download_kaggle_dataset():
    """Download and extract the Delhi Pollution AQI dataset from Kaggle."""
    
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    print("[*] Downloading dataset from Kaggle...")
    print("Dataset: vishardmehta/delhi-pollution-aqi-dataset")
    
    try:
        # Try to import kaggle
        import kaggle
        
        # Download the dataset
        kaggle.api.dataset_download_files(
            'vishardmehta/delhi-pollution-aqi-dataset',
            path=str(data_dir),
            unzip=True
        )
        
        print("[SUCCESS] Dataset downloaded successfully!")
        print(f"Location: {data_dir.absolute()}")
        
        # List downloaded files
        print("\nDownloaded files:")
        for file in data_dir.iterdir():
            if file.is_file():
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  - {file.name} ({size_mb:.2f} MB)")
        
        return True
        
    except ImportError:
        print("[ERROR] kaggle package not installed.")
        print("   Install it with: pip install kaggle")
        return False
        
    except Exception as e:
        print(f"[ERROR] Error downloading dataset: {str(e)}")
        print("\nManual download instructions:")
        print("   1. Go to: https://www.kaggle.com/datasets/vishardmehta/delhi-pollution-aqi-dataset")
        print("   2. Click 'Download' button")
        print(f"   3. Extract the ZIP file to: {data_dir.absolute()}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Delhi Pollution AQI Dataset Downloader")
    print("=" * 60)
    
    success = download_kaggle_dataset()
    
    if success:
        print("\n[SUCCESS] Ready to proceed with data preprocessing!")
    else:
        print("\n[WARNING] Please download the dataset manually.")

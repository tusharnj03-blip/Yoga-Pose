import os
import sys
import zipfile
from pathlib import Path

def setup_kaggle_instructions():
    instructions = """
========================================================================
🔑 Kaggle Dataset Download Instructions
========================================================================
To download a real Yoga Pose Dataset, follow these steps:

1. Create a Kaggle Account (https://www.kaggle.com).
2. Go to your Account page, scroll to the "API" section, and click "Create New API Token".
3. This downloads a file named 'kaggle.json'.
4. Move 'kaggle.json' to your home folder:
   - On Windows: C:\\Users\\<YourUsername>\\.kaggle\\kaggle.json
   - On Mac/Linux: ~/.kaggle/kaggle.json

Once done, run this script again or execute:
   kaggle datasets download -d nirmalsankalana/yoga-poses-dataset -p data/
   
Or manually download the dataset zip from:
   https://www.kaggle.com/datasets/nirmalsankalana/yoga-poses-dataset
and extract it into the 'data/raw' directory.
========================================================================
"""
    print(instructions)

def main():
    home_dir = Path.home()
    kaggle_json = home_dir / ".kaggle" / "kaggle.json"
    
    data_dir = Path("data")
    raw_dir = data_dir / "raw"
    data_dir.mkdir(exist_ok=True)
    raw_dir.mkdir(exist_ok=True)
    
    if not kaggle_json.exists():
        setup_kaggle_instructions()
        return

    print("Kaggle credentials found at:", kaggle_json)
    print("Attempting to download 'nirmalsankalana/yoga-poses-dataset' using Kaggle API...")
    
    try:
        import kaggle
        kaggle.api.authenticate()
        
        # Download dataset
        dataset_slug = "nirmalsankalana/yoga-poses-dataset"
        print(f"Downloading {dataset_slug} to {data_dir}...")
        kaggle.api.dataset_download_files(dataset_slug, path=str(data_dir), unzip=True)
        print("Download and extraction completed successfully!")
        
        # Verify raw directory structure
        # The dataset contains folders inside 'dataset' or similar. We should reorganize or warn if needed.
        print(f"Images extracted. Please verify they are organized under: {raw_dir}")
        
    except ImportError:
        print("\n[Warning] Kaggle python package is not installed.")
        print("Please install it inside the environment: pip install kaggle")
        setup_kaggle_instructions()
    except Exception as e:
        print("\nAn error occurred while downloading via Kaggle API:")
        print(e)
        setup_kaggle_instructions()

if __name__ == "__main__":
    main()

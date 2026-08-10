"""
download_kaggle_dataset.py
----------------------------
Downloads the REAL Kaggle "Vehicle Insurance Claim Fraud Detection" dataset
(shivamb/vehicle-claim-fraud-detection) and saves it into this folder as
carclaims.csv -- the exact filename the notebook already reads, so no other
code needs to change afterwards.

Prerequisites
-------------
1. A Kaggle account and API token:
     Kaggle website -> Account -> "Create New API Token"
     (downloads a kaggle.json file)
2. Put that file at ~/.kaggle/kaggle.json (chmod 600 recommended on
   Linux/macOS), OR set the KAGGLE_USERNAME and KAGGLE_KEY environment
   variables instead.
3. pip install kaggle

Usage
-----
    python download_kaggle_dataset.py

See DATA_SOURCE.md for the full explanation of why this project ships with a
synthetic stand-in instead of this file already being present.
"""

import shutil
import sys
import zipfile
from pathlib import Path

DATASET_SLUG = "shivamb/vehicle-claim-fraud-detection"
THIS_DIR = Path(__file__).resolve().parent
TARGET_CSV = THIS_DIR / "carclaims.csv"


def main():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package isn't installed. Run:  pip install kaggle")
        sys.exit(1)
    except OSError as e:
        print("Kaggle API credentials not found or invalid.")
        print("Expected ~/.kaggle/kaggle.json, or KAGGLE_USERNAME / KAGGLE_KEY env vars.")
        print(f"Underlying error: {e}")
        sys.exit(1)

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading '{DATASET_SLUG}' from Kaggle...")
    api.dataset_download_files(DATASET_SLUG, path=str(THIS_DIR), unzip=False, quiet=False)

    zip_path = THIS_DIR / f"{DATASET_SLUG.split('/')[-1]}.zip"
    if not zip_path.exists():
        # Kaggle's API sometimes names the zip after the dataset title instead
        # of the slug -- fall back to the newest .zip in the folder.
        zips = sorted(THIS_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not zips:
            print("Download finished but no .zip file was found. Check the Kaggle output above.")
            sys.exit(1)
        zip_path = zips[0]

    print(f"Unzipping {zip_path.name}...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(THIS_DIR)
    zip_path.unlink()

    # The real dataset's file is typically named fraud_oracle.csv or similar;
    # find the extracted CSV and rename/copy it to carclaims.csv.
    candidates = [p for p in THIS_DIR.glob("*.csv") if p.name != "carclaims.csv"]
    if not candidates:
        print("No CSV found after unzipping -- check the folder contents manually.")
        sys.exit(1)

    source_csv = candidates[0]
    if TARGET_CSV.exists():
        backup = THIS_DIR / "carclaims.synthetic_backup.csv"
        print(f"Backing up the existing synthetic file to {backup.name}")
        shutil.move(str(TARGET_CSV), str(backup))
    shutil.move(str(source_csv), str(TARGET_CSV))

    print(f"\nDone. Real Kaggle data is now at: {TARGET_CSV}")
    print("Re-run the notebook top to bottom to retrain on real data.")


if __name__ == "__main__":
    main()

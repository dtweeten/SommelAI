# Downloads the Wine Reviews dataset from Kaggle into the data/ folder.
# Run once:  python get_data.py

import os
import shutil
import kagglehub

# Download the dataset (Kaggle saves it to a hidden cache folder)
download_path = kagglehub.dataset_download("zynicide/wine-reviews")

# Copy the one file we need into our own data/ folder
os.makedirs("data", exist_ok=True)
source = os.path.join(download_path, "winemag-data-130k-v2.csv")
shutil.copy(source, "data/winemag-data-130k-v2.csv")

print("Saved to data/winemag-data-130k-v2.csv")
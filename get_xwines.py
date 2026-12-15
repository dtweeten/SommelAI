# Downloads the X-Wines Slim dataset from Kaggle into data/x-wines-slim/
# Run once:  python get_xwines.py

import os
import shutil
import kagglehub

# Download the Slim version (Kaggle saves it to a hidden cache folder)
download_path = kagglehub.dataset_download("rogerioxavier/x-wines-slim-version")

# Copy just the two CSV files we need into our data/ folder
os.makedirs("data/x-wines-slim", exist_ok=True)
for name in ["XWines_Slim_1K_wines.csv", "XWines_Slim_150K_ratings.csv"]:
    shutil.copy(os.path.join(download_path, name), f"data/x-wines-slim/{name}")
    print("Saved", name)
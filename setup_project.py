# One-time setup for SommelAI.
# Installs all packages (app + building tools), then downloads both datasets.
# Run from the main folder:  python setup_project.py

import subprocess
import sys
from pathlib import Path


def run(command, label):
    # Run one step and stop with a clear message if it fails
    print(f"\n=== {label} ===")
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(f"Setup stopped: '{label}' failed. See the error above.")


# 1. Install the app's packages plus the building tools (notebooks, Kaggle download)
run([sys.executable, "-m", "pip", "install", "-r", "requirements-dev.txt"],
    "Installing packages")

# 2. Download the 130K wine reviews (skip if we already have them)
if Path("data/winemag-data-130k-v2.csv").exists():
    print("\n=== Wine reviews already downloaded, skipping ===")
else:
    run([sys.executable, "get_data.py"], "Downloading wine reviews")

# 3. Download X-Wines Slim (skip if we already have it)
if Path("data/x-wines-slim/XWines_Slim_150K_ratings.csv").exists():
    print("\n=== X-Wines already downloaded, skipping ===")
else:
    run([sys.executable, "get_xwines.py"], "Downloading X-Wines")

print("\nAll set! Open a notebook and start working.")

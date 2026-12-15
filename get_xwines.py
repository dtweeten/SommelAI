# Downloads the X-Wines dataset from GitHub into data/x-wines/
# Run once:  python get_xwines.py

import subprocess
from pathlib import Path

target = Path("data/x-wines")

# Copy the X-Wines GitHub repo (only the latest version, to save space)
if not target.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/rogerioxavier/X-Wines.git", str(target)],
        check=True,
    )

# List every data file we got, with its size
print("Files found:")
for f in sorted(target.rglob("*")):
    if f.suffix in [".csv", ".zip"]:
        size_mb = f.stat().st_size / 1_000_000
        print(f"  {f}  ({size_mb:.1f} MB)")
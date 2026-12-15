import kagglehub

import shutil
from pathlib import Path

RAW_DIR = Path("data/raw")
TARGET = RAW_DIR / "Tweets.csv"

def main():
    if TARGET.exists():
        print(f"{TARGET} already exists. Skipping download.")
        return
    
    # kagglehub caches in ~/.cache/kagglehub, so this only downloads the first time
    path = Path(kagglehub.dataset_download("crowdflower/twitter-airline-sentiment"))
    print("Kaggle files at:", path)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(path / "Tweets.csv", TARGET)
    print("Copied to:", TARGET)

if __name__ == "__main__":
     main()
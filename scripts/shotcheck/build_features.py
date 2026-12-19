"""
Shotcheck stage: compute and cache HOG + HSV features for every split (scripts/shotcheck/features.py).

Runs once after make_dataset; train_classical and evaluate read the cache.
"""

from scripts.shotcheck.features import CACHE_DIR, split_features
from scripts.shotcheck.make_dataset import SPLITS, load_split


def main():
    for split in SPLITS:
        X, y = split_features(load_split(split), CACHE_DIR / f"{split}.npz")
        print(f"{split:5s}: X {X.shape}, y {y.shape}")


if __name__ == "__main__":
    main()

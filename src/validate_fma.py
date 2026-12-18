from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path("data/raw/fma/fma_metadata")

def validate_dataset():
    print("Loading tracks...")

    tracks = pd.read_csv(DATA_DIR / "tracks.csv", header=[0, 1], index_col=0, low_memory=False)

    print("Loading audio features...")

    features = pd.read_csv(DATA_DIR / "features.csv", header=[0, 1, 2], index_col=0, dtype=np.float32)

    print("\n--- DATASET SHAPE ---")
    print("Tracks:", tracks.shape)
    print("Audio features:", features.shape)

    print("\n--- DATA QUALITY ---")
    print("Duplicate track IDs:",
          tracks.index.duplicated().sum())

    print("Duplicate feature IDs:", features.index.duplicated().sum())

    print("Missing audio values:", features.isna().sum().sum())

    print("Infinite audio values:", np.isinf(features.to_numpy()).sum())

    print("\n--- TRACK MATCHING ---")

    common_ids = tracks.index.intersection(features.index)

    print("Matched tracks:", len(common_ids))

    print("Tracks without audio features:",
          len(tracks.index.difference(features.index)))

    print("Features without track metadata:",
          len(features.index.difference(tracks.index)))

    print("\n--- GENRE DISTRIBUTION ---")
    print(tracks[("track", "genre_top")].value_counts())

    print("\n--- DATASET SUBSETS ---")
    print(tracks[("set", "subset")].value_counts())

    print("\n--- MEMORY USAGE ---")

    print("Tracks (MB):", round(tracks.memory_usage(deep=True).sum() / 1024**2, 2))

    print("Features (MB):", round(features.memory_usage(deep=True).sum() / 1024**2, 2))


if __name__ == "__main__":
    validate_dataset()
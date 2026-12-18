from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/fma/fma_metadata")

def inspect_dataset():

    tracks = pd.read_csv(DATA_DIR / "tracks.csv", header=[0, 1], index_col=0, nrows=5)

    features = pd.read_csv(DATA_DIR / "features.csv", header=[0, 1, 2], index_col=0, nrows=5)
    genres = pd.read_csv(DATA_DIR / "genres.csv", index_col=0)

    print("\n--- TRACKS ---")
    print("Sample shape:", tracks.shape)
    print(tracks.head())
    print("Column groups:")
    print(tracks.columns.get_level_values(0).unique().tolist())

    print("\n--- AUDIO FEATURES ---")
    print("Sample shape:", features.shape)
    print(features.head())
    print("Feature groups:")
    print(features.columns.get_level_values(0).unique().tolist())

    print("\n--- GENRES ---")
    print("Shape:", genres.shape)
    print(genres.head())


if __name__ == "__main__":
    inspect_dataset()
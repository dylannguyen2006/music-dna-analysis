from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / \
    "data/raw/fma/fma_metadata"


SUBSETS = {
    "small": ["small"],
    "medium": ["small", "medium"],
    "large": ["small", "medium", "large"]}


def load_fma(subset="small"):
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset: {subset}")

    tracks = pd.read_csv(DATA_DIR / "tracks.csv", header=[0, 1], index_col=0, low_memory=False)

    features = pd.read_csv(DATA_DIR / "features.csv", header=[0, 1, 2], index_col=0, dtype=np.float32)

    mask = tracks[("set", "subset")].isin(SUBSETS[subset])

    tracks = tracks.loc[mask].copy()
    features = features.loc[tracks.index].copy()
    return tracks, features


if __name__ == "__main__":
    tracks, features = load_fma("small")

    print("\n--- FMA SMALL ---")
    print("Tracks:", tracks.shape)
    print("Features:", features.shape)

    print("\n--- GENRE DISTRIBUTION ---")
    print(tracks[("track", "genre_top")].value_counts(dropna=False))

    print("\n--- DATA SPLITS ---")
    print(tracks[("set", "split")].value_counts(dropna=False))

    print("\n--- INDEX VALIDATION ---")
    print("Indexes aligned:", tracks.index.equals(features.index))
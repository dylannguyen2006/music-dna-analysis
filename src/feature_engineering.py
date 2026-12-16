# MusicDNA - Feature Engineering
# Author: Dylan Nguyen

from pathlib import Path
from datetime import datetime
import pandas as pd

INPUT_PATH = Path(
    "data/processed/personal_playlist_enriched.csv"
)

OUTPUT_PATH = Path(
    "data/processed/personal_playlist_features.csv"
)

GENRE_MAPPING = {
    "Hip-Hop/Rap": "Hip-Hop/Rap",
    "Hip-Hop": "Hip-Hop/Rap",
    "Rap": "Hip-Hop/Rap",
    "Alternative Rap": "Hip-Hop/Rap",

    "Pop": "Pop",
    "K-Pop": "Pop",
    "Mandopop": "Pop",

    "R&B/Soul": "R&B/Soul",

    "Alternative": "Alternative/Indie",
    "Indie Rock": "Alternative/Indie",

    "Afro-Pop": "Afro",
    "Afro-Beat": "Afro",

    "Soundtrack": "Soundtrack",
    "Worldwide": "Worldwide"
}


def engineer_features(df):
    df = df.copy()

    df["genre_group"] = (df["genre"].map(GENRE_MAPPING).fillna("Other"))

    df["release_decade"] = (df["release_year"] // 10 * 10).astype("Int64")

    current_year = datetime.now().year
    df["song_age"] = current_year - df["release_year"]

    return df


def summarize_features(df):
    print("\n--- Feature Dataset ---")
    print("Shape:", df.shape)

    print("\n--- Standardized Genres ---")
    print(df["genre_group"].value_counts())

    print("\n--- Genre Percentages ---")
    print(
        df["genre_group"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n--- Release Decades ---")
    print(
        df["release_decade"]
        .value_counts()
        .sort_index()
    )

    print("\n--- Song Age Statistics ---")
    print(df["song_age"].describe())

    print("\n--- Missing Values ---")
    print(df.isna().sum())


if __name__ == "__main__":
    df = pd.read_csv(
        INPUT_PATH,
        dtype={"track_id": "string"}
    )

    df = engineer_features(df)

    summarize_features(df)

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\nDataset saved to:", OUTPUT_PATH)

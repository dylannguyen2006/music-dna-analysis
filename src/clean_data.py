# MusicDNA - Data Cleaning
# Author: Dylan Nguyen

from pathlib import Path
import pandas as pd

INPUT_PATH = Path("data/processed/personal_playlist.csv")
OUTPUT_PATH = Path("data/processed/personal_playlist_clean.csv")


def load_data(path):
    return pd.read_csv(
        path,
        dtype={"track_id": "string"}
    )


def clean_data(df):
    df = df.copy()

    text_columns = [
        "track_name",
        "artist_name",
        "album_name",
        "composer"
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.normalize("NFC")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    df["duration_min"] = df["duration_sec"] / 60

    return df


def validate_data(df):
    print("\n--- Cleaned Dataset ---")
    print("Shape:", df.shape)

    print("\n--- Invalid Durations ---")
    print((df["duration_ms"] <= 0).sum())

    print("\n--- Duration Statistics (minutes) ---")
    print(df["duration_min"].describe())

    print("\n--- Missing Values ---")
    print(df.isna().sum())

    print("\n--- Duplicate Track IDs ---")
    print(df["track_id"].dropna().duplicated().sum())


if __name__ == "__main__":
    df = load_data(INPUT_PATH)

    df = clean_data(df)

    validate_data(df)

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\nCleaned dataset saved to:", OUTPUT_PATH)

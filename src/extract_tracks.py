# MusicDNA - Track Metadata Extraction
# Author: Dylan Nguyen

import json
from pathlib import Path
import pandas as pd

INPUT_PATH = Path("data/raw/playlist_raw.json")
OUTPUT_PATH = Path("data/processed/personal_playlist.csv")

def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_tracks(raw_data):
    sections = raw_data["data"][0]["data"]["sections"]

    for section in sections:
        if section.get("itemKind") == "trackLockup":
            return section["items"]

    raise ValueError("Track list not found.")


def extract_metadata(tracks):
    records = []

    for position, track in enumerate(tracks, start=1):
        descriptor = track.get("contentDescriptor") or {}
        identifiers = descriptor.get("identifiers") or {}

        album_links = track.get("tertiaryLinks") or []

        album_name = (
            album_links[0].get("title")
            if album_links else None
        )

        duration = track.get("duration")

        record = {
            "track_id": identifiers.get("storeAdamID"),
            "track_name": track.get("title"),
            "artist_name": track.get("artistName"),
            "album_name": album_name,
            "duration_ms": duration,
            "duration_sec": (
                duration / 1000
                if duration is not None else None
            ),
            "composer": track.get("composer"),
            "is_explicit": track.get("showExplicitBadge"),
            "track_url": descriptor.get("url"),
            "playlist_position": position
        }

        records.append(record)

    return pd.DataFrame(records)


def validate_data(df):
    print("\n--- Dataset Summary ---")
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Unique tracks:", df["track_id"].nunique())
    print("Unique artists:", df["artist_name"].nunique())

    print("\n--- Missing Values ---")
    print(df.isna().sum())

    print("\n--- Duplicate Track IDs ---")
    print(df["track_id"].dropna().duplicated().sum())

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Dataset Preview ---")
    print(df[[
        "track_name",
        "artist_name",
        "duration_sec"
    ]].head())


if __name__ == "__main__":
    raw_data = load_json(INPUT_PATH)

    tracks = find_tracks(raw_data)

    df = extract_metadata(tracks)

    validate_data(df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\nDataset saved to:", OUTPUT_PATH)

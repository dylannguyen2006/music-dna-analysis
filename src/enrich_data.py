# MusicDNA - Data Enrichment
# Author: Dylan Nguyen

import pandas as pd
import requests
import time
from pathlib import Path

API_URL = "https://itunes.apple.com/lookup"
BATCH_SIZE = 50
REQUEST_DELAY = 3

def lookup_track(track_id):
    params = {
        "id": track_id,
        "country": "US"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    print("Status code:", response.status_code)
    print("Result count:", data.get("resultCount"))

    for track in data.get("results", []):
        print("\n--- Track Metadata ---")

        fields = [
            "trackId",
            "trackName",
            "artistName",
            "collectionName",
            "primaryGenreName",
            "releaseDate",
            "trackTimeMillis",
            "kind",
            "wrapperType"
        ]

        for field in fields:
            print(f"{field}: {track.get(field)}")


def lookup_batch(track_ids):
    params = {
        "id": ",".join(track_ids),
        "country": "US"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    records = []

    for track in data.get("results", []):
        if track.get("kind") != "song":
            continue

        records.append({
            "track_id": str(track["trackId"]),
            "genre": track.get("primaryGenreName"),
            "release_date": track.get("releaseDate")
        })

    print("Requested tracks:", len(track_ids))
    print("API result count:", data.get("resultCount"))
    print("Extracted songs:", len(records))

    return pd.DataFrame(
        records,
        columns=["track_id", "genre", "release_date"]
    )


def enrich_playlist(df):
    track_ids = df["track_id"].tolist()
    all_metadata = []

    total_batches = (
        len(track_ids) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for i in range(0, len(track_ids), BATCH_SIZE):
        batch = track_ids[i:i + BATCH_SIZE]
        batch_number = i // BATCH_SIZE + 1

        print(f"\n--- Batch {batch_number}/{total_batches} ---")

        try:
            metadata = lookup_batch(batch)
            all_metadata.append(metadata)

        except (requests.RequestException, ValueError) as error:
            print("Batch failed:", error)

        if i + BATCH_SIZE < len(track_ids):
            time.sleep(REQUEST_DELAY)

    if not all_metadata:
        raise RuntimeError("No metadata retrieved.")

    metadata_df = pd.concat(
        all_metadata,
        ignore_index=True
    )

    metadata_df = metadata_df.drop_duplicates(
        subset="track_id"
    )

    return metadata_df


def merge_metadata(df, metadata_df):
    enriched_df = df.merge(
        metadata_df,
        on="track_id",
        how="left",
        validate="one_to_one"
    )

    enriched_df["release_date"] = pd.to_datetime(
        enriched_df["release_date"],
        errors="coerce",
        utc=True
    )

    enriched_df["release_year"] = (
        enriched_df["release_date"]
        .dt.year
        .astype("Int64")
    )

    return enriched_df



if __name__ == "__main__":
    input_path = Path(
        "data/processed/personal_playlist_clean.csv"
    )

    output_path = Path(
        "data/processed/personal_playlist_enriched.csv"
    )

    df = pd.read_csv(
        input_path,
        dtype={"track_id": "string"}
    )

    metadata_df = enrich_playlist(df)

    enriched_df = merge_metadata(df, metadata_df)

    matched_count = df["track_id"].isin(
        metadata_df["track_id"]
    ).sum()

    print("\n--- Enrichment Summary ---")
    print("Original tracks:", len(df))
    print("Matched tracks:", matched_count)
    print("Unmatched tracks:", len(df) - matched_count)

    print(
        "Match rate:",
        f"{matched_count / len(df):.2%}"
    )

    print("Dataset shape:", enriched_df.shape)

    print("\n--- Missing Values ---")
    print(enriched_df.isna().sum())

    print("\n--- Genre Distribution ---")
    print(enriched_df["genre"].value_counts())

    print("\n--- Release Year Distribution ---")
    print(
        enriched_df["release_year"]
        .value_counts()
        .sort_index()
    )

    enriched_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print("\nDataset saved to:", output_path)


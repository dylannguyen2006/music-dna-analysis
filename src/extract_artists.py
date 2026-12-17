import pandas as pd
from pathlib import Path
from extract_tracks import load_json, find_tracks


def extract_artists(tracks):
    records = []

    for track in tracks:
        track_id = (
            track.get("contentDescriptor", {})
            .get("identifiers", {})
            .get("storeAdamID")
        )

        for link in track.get("subtitleLinks", []):
            descriptor = (
                link.get("segue", {})
                .get("destination", {})
                .get("contentDescriptor", {})
            )

            if descriptor.get("kind") != "artist":
                continue

            artist_id = (
                descriptor.get("identifiers", {})
                .get("storeAdamID")
            )

            artist_name = link.get("title")

            if track_id and artist_id and artist_name:
                records.append({
                    "track_id": str(track_id),
                    "artist_id": str(artist_id),
                    "artist_name": artist_name
                })

    return pd.DataFrame(
        records,
        columns=["track_id", "artist_id", "artist_name"]).drop_duplicates(
        subset=["track_id", "artist_id"])


if __name__ == "__main__":
    raw_data = load_json(Path("data/raw/playlist_raw.json"))
    tracks = find_tracks(raw_data)

    df = extract_artists(tracks)

    output_path = Path("data/processed/track_artists.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8")

    print("\n--- Artist Extraction Summary ---")
    print("Total tracks:", len(tracks))
    print("Track-artist relationships:", len(df))
    print("Unique artist IDs:", df["artist_id"].nunique())
    print("Tracks covered:", df["track_id"].nunique())
    print("Missing values:", df.isna().sum().sum())

    print("\n--- Preview ---")
    print(df.head(10).to_string(index=False))

    print("\nSaved to:", output_path)
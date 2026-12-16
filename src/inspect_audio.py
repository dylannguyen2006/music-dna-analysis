# MusicDNA - Audio Availability Inspection
# Author: Dylan Nguyen

import requests
import argparse

API_URL = "https://itunes.apple.com/lookup"


def inspect_audio(track_id):
    response = requests.get(
        API_URL,
        params={
            "id": track_id,
            "country": "US"
        },
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    for track in data.get("results", []):
        print("\n--- Audio Metadata ---")

        fields = [
            "trackId",
            "trackName",
            "artistName",
            "previewUrl",
            "trackTimeMillis",
            "primaryGenreName"
        ]

        for field in fields:
            print(f"{field}: {track.get(field)}")

        print("\n--- Available API Fields ---")

        for key in sorted(track.keys()):
            print(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inspect Apple Music track metadata"
    )

    parser.add_argument(
        "track_id",
        type=str,
        help="Apple Music track ID"
    )

    args = parser.parse_args()

    inspect_audio(args.track_id)

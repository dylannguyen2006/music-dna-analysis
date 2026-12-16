
# MusicDNA - JSON Structure Inspection
# Author: Dylan Nguyen

import json
from pathlib import Path

DATA_PATH = Path("data/raw/playlist_raw.json")


def inspect_structure(obj, depth=0, max_depth=5):
    if depth > max_depth:
        return

    indent = "    " * depth

    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{indent}{key}: {type(value).__name__}")

            if isinstance(value, (dict, list)):
                inspect_structure(
                    value, depth + 1, max_depth
                )

    elif isinstance(obj, list):
        print(f"{indent}List length: {len(obj)}")

        if obj:
            inspect_structure(
                obj[0], depth + 1, max_depth
            )



def inspect_sections(raw_data):
    sections = raw_data["data"][0]["data"]["sections"]

    print("\n--- Playlist Sections ---")

    for i, section in enumerate(sections):
        items = section.get("items", [])

        print(f"\nSection {i}")
        print("ID:", section.get("id"))
        print("Item kind:", section.get("itemKind"))
        print("Number of items:", len(items))

        if items and isinstance(items[0], dict):
            print("First item keys:", list(items[0].keys()))



def inspect_tracks(raw_data):
    sections = raw_data["data"][0]["data"]["sections"]

    for section in sections:
        if section.get("itemKind") == "trackLockup":
            tracks = section["items"]

            print("\nTotal tracks:", len(tracks))

            fields = [
                "id",
                "title",
                "artistName",
                "duration",
                "trackNumber",
                "subtitleLinks",
                "tertiaryLinks",
                "contentDescriptor",
                "composer",
                "showExplicitBadge"
            ]

            for i, track in enumerate(tracks[:3]):
                print(f"\n--- Track {i + 1} ---")

                for field in fields:
                    print(f"{field}: {track.get(field)}")

            return

    raise ValueError("Track list not found.")


if __name__ == "__main__":
    with DATA_PATH.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    inspect_tracks(raw_data)

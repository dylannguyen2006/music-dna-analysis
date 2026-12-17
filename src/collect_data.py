# MusicDNA - Data Collection
# Author: Dylan Nguyen

import argparse
import requests
from bs4 import BeautifulSoup
import json
from pathlib import Path


def fetch_playlist(url):
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )

    print("Status code:", response.status_code)

    response.raise_for_status()
    response.encoding = "utf-8"

    soup = BeautifulSoup(response.text, "html.parser")

    print("Page title:", soup.title.get_text(strip=True)
          if soup.title else "Not found")
    print("HTML size:", len(response.content), "bytes")

    return soup


def inspect_scripts(soup):
    scripts = soup.find_all("script")

    print("\nTotal script tags:", len(scripts))
    print("\n--- Script Inspection ---")

    for i, script in enumerate(scripts):
        content = script.get_text()

        print(
            f"Script {i}: "
            f"id={script.get('id')}, "
            f"type={script.get('type')}, "
            f"size={len(content)} characters"
        )



def extract_json(soup):
    script = soup.find(
        "script",
        id="serialized-server-data"
    )

    if script is None:
        raise ValueError("Playlist JSON not found.")

    data = json.loads(script.get_text())

    return data


def save_json(data, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    print("Saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect playlist data from Apple Music")

    parser.add_argument("playlist_url", type=str, help="Public Apple Music playlist URL")

    parser.add_argument("--output", type=Path, default=Path("data/raw/playlist_raw.json"), help="Output JSON file path")

    args = parser.parse_args()
    soup = fetch_playlist(args.playlist_url)
    data = extract_json(soup)

    save_json(data, args.output)

    print("\n--- JSON Extraction ---")
    print("Data type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))
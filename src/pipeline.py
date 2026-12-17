import argparse
import pandas as pd

from collect_data import fetch_playlist, extract_json
from extract_tracks import find_tracks, extract_metadata
from extract_artists import extract_artists
from clean_data import clean_data
from enrich_data import enrich_playlist, merge_metadata
from feature_engineering import engineer_features
from music_profile import generate_music_profile

def run_pipeline(playlist_url):

    print("\n[1/6] Collecting playlist data...")
    soup = fetch_playlist(playlist_url)
    raw_data = extract_json(soup)

    print("\n[2/6] Extracting tracks and artists...")
    tracks = find_tracks(raw_data)
    df = extract_metadata(tracks)
    artists_df = extract_artists(tracks)

    print("Tracks extracted:", len(df))

    print("\n[3/6] Cleaning data...")
    df = clean_data(df)

    print("\n[4/6] Enriching metadata...")
    metadata_df = enrich_playlist(df)
    df = merge_metadata(df, metadata_df)

    print("\n[5/6] Engineering features...")
    df = engineer_features(df)

    print("\n[6/6] Generating music profile...")
    profile = generate_music_profile(df, artists_df)

    return {
        "tracks": df,
        "artists": artists_df,
        "profile": profile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MusicDNA Automated Playlist Analysis")

    parser.add_argument("--url", required=True, help="Public Apple Music playlist URL")
    args = parser.parse_args()
    results = run_pipeline(args.url)
    print("\n--- Unmapped Genres ---")
    tracks_df = results["tracks"]
    unmapped_genres = tracks_df.loc[tracks_df["genre_group"] == "Other","genre"].value_counts()
    print(unmapped_genres.to_string())

    print("\n--- MusicDNA Analysis Complete ---")

    for section, result in results["profile"].items():
        print(f"\n--- {section.replace('_', ' ').title()} ---")

        if isinstance(result, pd.DataFrame):
            print(result.head(10).to_string())

        elif isinstance(result, dict):
            for key, value in result.items():
                print(f"{key}: {value}")
import argparse
from spotipy.exceptions import SpotifyException
from spotify_auth import get_spotify_client


def inspect_track(track_id):
    spotify = get_spotify_client()

    try:
        track = spotify.track(track_id)

        print("\n--- Spotify Track Metadata ---")
        print("Track ID:", track["id"])
        print("Track name:", track["name"])
        print("Artists:", ", ".join(artist["name"] for artist in track["artists"]))
        print("Album:", track["album"]["name"])
        print("Release date:", track["album"]["release_date"])
        print("Duration (ms):", track["duration_ms"])
        print("\n--- Available Fields ---")
        print(sorted(track.keys()))

    except SpotifyException as error:
        print("HTTP status:", error.http_status)
        print("API error:", error.msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect Spotify track metadata")

    parser.add_argument("track_id")

    args = parser.parse_args()

    inspect_track(args.track_id)
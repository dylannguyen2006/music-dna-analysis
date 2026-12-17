import os
import spotipy

from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials


def get_spotify_client():
    load_dotenv()

    client_id = os.getenv("SPOTIPY_CLIENT_ID")
    client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise ValueError("Missing Spotify API credentials.")

    auth_manager = SpotifyClientCredentials(client_id=client_id, client_secret=client_secret)

    spotify = spotipy.Spotify(auth_manager=auth_manager)
    return spotify


if __name__ == "__main__":
    spotify = get_spotify_client()
    token = spotify.auth_manager.get_access_token(as_dict=False)
    print("\n--- Spotify Authentication ---")
    print("Access token received:", bool(token))
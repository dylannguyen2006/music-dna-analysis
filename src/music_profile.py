import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date

def calculate_basic_stats(df):
    return {
        "total_tracks": len(df),
        "unique_tracks": df["track_id"].nunique(),
        "unique_artist_credits": df["artist_name"].nunique(),
        "unique_genres": df["genre_group"].nunique(),
        "average_duration_min": round(
            float(df["duration_min"].mean()), 2
        ),
        "median_release_year": float(
            df["release_year"].median()
        )
    }


def calculate_genre_profile(df):
    genre_counts = df["genre_group"].value_counts()

    genre_summary = pd.DataFrame({
        "track_count": genre_counts,
        "percentage": (
            genre_counts / len(df) * 100
        ).round(2)
    })

    return genre_summary


def calculate_artist_profile(df, artists_df):
    artist_summary = (
        artists_df.groupby("artist_id")
        .agg(
            artist_name=("artist_name", "first"),
            track_count=("track_id", "nunique")
        )
        .reset_index()
        .sort_values("track_count", ascending=False)
    )

    artist_summary["playlist_share"] = (
        artist_summary["track_count"] / len(df) * 100
    ).round(2)

    return artist_summary


def calculate_genre_diversity(df):
    probabilities = df["genre_group"].value_counts(
        normalize=True
    )

    num_genres = len(probabilities)

    entropy = -np.sum(
        probabilities * np.log(probabilities)
    )

    max_entropy = np.log(num_genres) if num_genres > 1 else 0

    diversity_score = (
        entropy / max_entropy * 100
        if num_genres > 1
        else 0.0
    )

    effective_genres = np.exp(entropy)

    return {
        "num_genres": num_genres,
        "shannon_entropy": round(float(entropy), 4),
        "max_entropy": round(float(max_entropy), 4),
        "diversity_score": round(float(diversity_score), 2),
        "effective_genres": round(float(effective_genres), 2)
    }


def calculate_release_profile(df):
    current_year = date.today().year

    release_years = df["release_year"].dropna()

    year_counts = release_years.value_counts()

    recent_cutoff = current_year - 5

    recent_tracks = release_years[
        release_years >= recent_cutoff
    ]

    return {
        "oldest_release_year": int(release_years.min()),
        "newest_release_year": int(release_years.max()),
        "dominant_release_year": int(year_counts.idxmax()),
        "average_song_age": round(
            float((current_year - release_years).mean()), 2
        ),
        "recent_cutoff_year": recent_cutoff,
        "recent_music_share": round(
            len(recent_tracks) / len(release_years) * 100, 2
        )
    }


def validate_input(df, artists_df):
    required_track_columns = {
        "track_id",
        "artist_name",
        "genre_group",
        "duration_min",
        "release_year"}

    required_artist_columns = {
        "track_id",
        "artist_id",
        "artist_name"}

    if df.empty:
        raise ValueError("Playlist is empty.")

    missing_track_columns = (required_track_columns - set(df.columns))

    if missing_track_columns:
        raise ValueError(
            f"Missing track columns: {missing_track_columns}")

    missing_artist_columns = (required_artist_columns - set(artists_df.columns))

    if missing_artist_columns:
        raise ValueError(f"Missing artist columns: {missing_artist_columns}")

    if df["track_id"].isna().any():
        raise ValueError("Missing track IDs.")

    if df["track_id"].duplicated().any():
        raise ValueError("Duplicate track IDs detected.")

    if (df["duration_min"].isna().any() or (df["duration_min"] <= 0).any()):
        raise ValueError("Invalid track duration detected.")

    if df["release_year"].dropna().empty:
        raise ValueError("No valid release years available.")

    if df["genre_group"].dropna().empty:
        raise ValueError("No genre information available.")

    if not set(artists_df["track_id"]).issubset(set(df["track_id"])):
        raise ValueError("Artist and track datasets do not match.")


def generate_music_profile(df, artists_df):
    validate_input(df, artists_df)

    return {
        "basic_stats": calculate_basic_stats(df),
        "genre_profile": calculate_genre_profile(df),
        "artist_profile": calculate_artist_profile(df, artists_df),
        "genre_diversity": calculate_genre_diversity(df),
        "release_profile": calculate_release_profile(df)}


if __name__ == "__main__":
    df = pd.read_csv("data/processed/personal_playlist_features.csv", dtype={"track_id": str})

    artists_df = pd.read_csv("data/processed/track_artists.csv", dtype={"track_id": str, "artist_id": str})

    profile = generate_music_profile(df, artists_df)
    for section, result in profile.items():
        print(f"\n--- {section.replace('_', ' ').title()} ---")

        if isinstance(result, pd.DataFrame):
            print(result.head(10).to_string())

        elif isinstance(result, dict):
            for key, value in result.items():
                print(f"{key}: {value}")
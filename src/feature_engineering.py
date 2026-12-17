# MusicDNA - Feature Engineering
# Author: Dylan Nguyen

from pathlib import Path
from datetime import datetime
import pandas as pd

INPUT_PATH = Path(
    "data/processed/personal_playlist_enriched.csv"
)

OUTPUT_PATH = Path(
    "data/processed/personal_playlist_features.csv"
)

GENRE_MAPPING = {
    # Hip-Hop / Rap
    "Hip-Hop/Rap": "Hip-Hop/Rap",
    "Hip-Hop": "Hip-Hop/Rap",
    "Rap": "Hip-Hop/Rap",
    "Alternative Rap": "Hip-Hop/Rap",
    "East Coast Rap": "Hip-Hop/Rap",
    "West Coast Rap": "Hip-Hop/Rap",
    "Underground Rap": "Hip-Hop/Rap",
    "Trap": "Hip-Hop/Rap",

    # Pop
    "Pop": "Pop",
    "K-Pop": "Pop",
    "J-Pop": "Pop",
    "Mandopop": "Pop",
    "Cantopop": "Pop",
    "French Pop": "Pop",
    "Indie Pop": "Pop",
    "Teen Pop": "Pop",

    # R&B / Soul
    "R&B/Soul": "R&B/Soul",
    "R&B": "R&B/Soul",
    "Soul": "R&B/Soul",
    "Neo-Soul": "R&B/Soul",
    "Contemporary R&B": "R&B/Soul",
    "Funk": "R&B/Soul",

    # Alternative / Indie
    "Alternative": "Alternative/Indie",
    "Indie Rock": "Alternative/Indie",
    "Alternative Rock": "Alternative/Indie",

    # Rock
    "Rock": "Rock",
    "Hard Rock": "Rock",
    "Classic Rock": "Rock",
    "Metal": "Rock",
    "Heavy Metal": "Rock",
    "Punk": "Rock",

    # Electronic / Dance
    "Dance": "Electronic/Dance",
    "Electronic": "Electronic/Dance",
    "House": "Electronic/Dance",
    "Techno": "Electronic/Dance",
    "Disco": "Electronic/Dance",
    "Ambient": "Electronic/Dance",
    "Trance": "Electronic/Dance",
    "Dubstep": "Electronic/Dance",
    "Drum & Bass": "Electronic/Dance",

    # Classical
    "Classical": "Classical",
    "Opera": "Classical",
    "Chamber Music": "Classical",

    # Instrumental
    "Instrumental": "Instrumental",
    "Solo Instrumental": "Instrumental",

    # Folk / Acoustic
    "Folk": "Folk/Acoustic",
    "Singer/Songwriter": "Folk/Acoustic",
    "Acoustic": "Folk/Acoustic",

    # Afro
    "Afro-Pop": "Afro",
    "Afro-Beat": "Afro",
    "Afrobeats": "Afro",

    # Latin
    "Latin": "Latin",
    "Urbano latino": "Latin",
    "Baile Funk": "Latin",
    "Reggaeton": "Latin",
    "Latin Pop": "Latin",

    # Jazz / Blues
    "Jazz": "Jazz/Blues",
    "Smooth Jazz": "Jazz/Blues",
    "Blues": "Jazz/Blues",

    # Country
    "Country": "Country",
    "Contemporary Country": "Country",

    # Reggae
    "Reggae": "Reggae",
    "Dancehall": "Reggae",

    # Religious
    "Christian": "Religious",
    "Gospel": "Religious",
    "Christian & Gospel": "Religious",

    # Other recognized categories
    "Soundtrack": "Soundtrack",
    "Worldwide": "Worldwide",
    "Holiday": "Holiday"
}


def engineer_features(df):
    df = df.copy()

    df["genre_group"] = (df["genre"].map(GENRE_MAPPING).fillna("Other"))

    df["release_decade"] = (df["release_year"] // 10 * 10).astype("Int64")

    current_year = datetime.now().year
    df["song_age"] = current_year - df["release_year"]

    return df


def summarize_features(df):
    print("\n--- Feature Dataset ---")
    print("Shape:", df.shape)

    print("\n--- Standardized Genres ---")
    print(df["genre_group"].value_counts())

    print("\n--- Genre Percentages ---")
    print(
        df["genre_group"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n--- Release Decades ---")
    print(
        df["release_decade"]
        .value_counts()
        .sort_index()
    )

    print("\n--- Song Age Statistics ---")
    print(df["song_age"].describe())

    print("\n--- Missing Values ---")
    print(df.isna().sum())


if __name__ == "__main__":
    df = pd.read_csv(
        INPUT_PATH,
        dtype={"track_id": "string"}
    )

    df = engineer_features(df)

    summarize_features(df)

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\nDataset saved to:", OUTPUT_PATH)

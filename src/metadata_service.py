import pandas as pd

class MetadataService:
    def __init__(self, tracks):
        self.metadata = tracks[[("track", "title"), ("artist", "name"), ("track", "genre_top")]].copy()

        self.metadata.columns = [ "title", "artist", "genre"]
        self.metadata.index = (self.metadata.index.astype("int64"))
        self.metadata.index.name = "track_id"

        if not self.metadata.index.is_unique:
            raise ValueError("Duplicate track IDs.")

    def get_track(self, track_id):
        if track_id not in self.metadata.index:
            raise KeyError(f"Track ID {track_id} not found.")

        track = self.metadata.loc[track_id]

        return {
            "track_id": int(track_id),
            "title": track["title"],
            "artist": track["artist"],
            "genre": track["genre"]}

    def enrich_recommendations(self, recommendations):
        enriched = recommendations.copy()
        enriched["track_id"] = (enriched["track_id"].astype("int64"))

        enriched = enriched.merge(self.metadata.reset_index(), on="track_id", how="left", validate="many_to_one", sort=False)

        return enriched[["track_id", "title", "artist", "genre", "similarity"]]


if __name__ == "__main__":
    from load_fma import load_fma

    tracks, features = load_fma("small")
    service = MetadataService(tracks)

    print("--- MUSICDNA METADATA SERVICE ---")
    print("\n--- SINGLE TRACK LOOKUP ---")
    track = service.get_track(2)

    for key, value in track.items():
        print(f"{key}: {value}")

    recommendations = pd.DataFrame({"track_id": [7492, 149953, 98584], "similarity": [0.5768, 0.5729, 0.5494]})

    print("\n--- ENRICHED RECOMMENDATIONS ---")
    enriched = service.enrich_recommendations(recommendations)

    print(enriched.to_string(index=False))
    print("\nMetadata service test completed.")
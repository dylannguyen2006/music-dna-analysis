from model_loader import ModelLoader
from recommendation_engine import RecommendationEngine
from clustering_engine import ClusteringEngine
from metadata_service import MetadataService
from load_fma import load_fma


class MusicDNAEngine:
    def __init__(self):
        self.models = ModelLoader().load()
        self.tracks, self.features = load_fma("small")

        self.recommender = RecommendationEngine(self.models)
        self.clustering = ClusteringEngine(self.models)

        self.metadata = MetadataService(self.tracks)

    def get_track_features(self, track_id):
        if track_id not in self.features.index:
            raise KeyError(f"Track ID {track_id} not found.")

        return self.features.loc[[track_id]].to_numpy()

    def analyze_track(self, track_id):
        track = self.metadata.get_track(track_id)
        features = self.get_track_features(track_id)
        audio_profile = self.clustering.predict(features)

        return {"track": track, "audio_profile": audio_profile}

    def recommend_tracks(self, track_id, n=10):
        features = self.get_track_features(track_id)
        recommendations = self.recommender.recommend(
            features,
            n_recommendations=n,
            exclude_track_id=track_id)

        return self.metadata.enrich_recommendations(recommendations)

    def get_music_dna(self, track_id, n=10):
        analysis = self.analyze_track(track_id)
        recommendations = self.recommend_tracks(track_id, n=n)

        return {
            "track": analysis["track"],
            "audio_profile": analysis["audio_profile"],
            "recommendations": recommendations}


if __name__ == "__main__":
    print("--- MUSICDNA UNIFIED ENGINE ---")

    engine = MusicDNAEngine()
    result = engine.get_music_dna(track_id=2, n=10)

    print("\n--- TRACK INFORMATION ---")
    for key, value in result["track"].items():
        print(f"{key}: {value}")

    print("\n--- AUDIO PROFILE ---")

    for key, value in result["audio_profile"].items():
        print(f"{key}: {value}")

    print("\n--- RECOMMENDATIONS ---")
    print(result["recommendations"].round(4).to_string(index=False))

    print("\nUnified engine test completed.")
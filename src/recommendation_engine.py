import numpy as np
import pandas as pd

from model_loader import ModelLoader


class RecommendationEngine:
    def __init__(self, models):
        self.models = models
        self.n_components = models.config["recommendation_components"]
        self.default_n = models.config["default_recommendations"]

    def transform_features(self, audio_features):
        features = np.asarray(audio_features, dtype=np.float32)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.shape != (
            1, self.models.scaler.n_features_in_
        ):
            raise ValueError("Expected one track with 518 audio features.")

        if not np.isfinite(features).all():
            raise ValueError("Audio features contain invalid values.")

        scaled = self.models.scaler.transform(features)
        transformed = self.models.pca.transform(scaled)
        return transformed[:, :self.n_components]

    def recommend(self, audio_features, n_recommendations=None, exclude_track_id=None):
        if n_recommendations is None:
            n_recommendations = self.default_n

        if n_recommendations < 1:
            raise ValueError("Number of recommendations must be positive.")

        embedding = self.transform_features(audio_features)
        extra = int(exclude_track_id is not None)

        n_neighbors = min(n_recommendations + extra, len(self.models.track_ids))

        distances, indices = (self.models.recommender.kneighbors(embedding,n_neighbors=n_neighbors))
        results = pd.DataFrame({"track_id": self.models.track_ids[indices[0]], "similarity": 1 - distances[0]})

        if exclude_track_id is not None:
            results = results[results["track_id"] != exclude_track_id]

        return results.head(n_recommendations).reset_index(drop=True)


if __name__ == "__main__":
    from load_fma import load_fma

    models = ModelLoader().load()
    engine = RecommendationEngine(models)
    tracks, features = load_fma("small")
    query_id = int(models.track_ids[0])

    feature_columns = pd.MultiIndex.from_tuples([tuple(col) for col in models.config["feature_columns"]], names=features.columns.names)

    query_features = features.loc[query_id, feature_columns].to_numpy()

    recommendations = engine.recommend(audio_features=query_features, n_recommendations=10, exclude_track_id=query_id)

    print("--- MUSICDNA RECOMMENDATION ENGINE ---")
    print("Query track ID:", query_id)

    print("Query title:", tracks.loc[query_id, ("track", "title")])

    print("\n--- RECOMMENDATIONS ---")
    print(recommendations.round(4))
    print("\nRecommendation engine test completed.")
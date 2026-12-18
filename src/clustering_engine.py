import numpy as np
from model_loader import ModelLoader

CLUSTER_PROFILES = {
    0: {
        "name": "Energetic & Bright",
        "description": (
            "Higher audio energy and spectral brightness."
        )
    },
    1: {
        "name": "Soft & Mellow",
        "description": (
            "Lower audio energy and spectral brightness."
        )
    }
}


class ClusteringEngine:
    def __init__(self, models):
        self.models = models
        self.n_components = models.config["clustering_components"]

    def transform_features(self, audio_features):
        features = np.asarray(audio_features, dtype=np.float32)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.shape != (
            1, self.models.scaler.n_features_in_):
            raise ValueError("Expected one track with 518 audio features.")

        if not np.isfinite(features).all():
            raise ValueError("Audio features contain invalid values.")

        scaled = self.models.scaler.transform(features)
        transformed = self.models.pca.transform(scaled)
        return transformed[:, :self.n_components]

    def predict(self, audio_features):
        embedding = self.transform_features(audio_features)

        cluster_id = int(self.models.kmeans.predict(embedding)[0])

        distances = self.models.kmeans.transform(embedding)[0]

        profile = CLUSTER_PROFILES[cluster_id]

        return {
            "cluster_id": cluster_id,
            "cluster_name": profile["name"],
            "description": profile["description"],
            "distance_to_centroid": float(
                distances[cluster_id])}


if __name__ == "__main__":
    import pandas as pd
    from load_fma import load_fma

    models = ModelLoader().load()
    engine = ClusteringEngine(models)
    tracks, features = load_fma("small")
    query_id = int(models.track_ids[0])

    feature_columns = pd.MultiIndex.from_tuples(
        [
            tuple(col)
            for col in models.config["feature_columns"]
        ],
        names=features.columns.names
    )

    query_features = features.loc[query_id, feature_columns].to_numpy()

    result = engine.predict(query_features)

    print("--- MUSICDNA CLUSTERING ENGINE ---")
    print("Track ID:", query_id)
    print("Track title:", tracks.loc[query_id, ("track", "title")])

    print("\n--- AUDIO PROFILE ---")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nClustering engine test completed.")
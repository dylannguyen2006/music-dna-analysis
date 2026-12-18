import json
import joblib
import numpy as np
import sklearn
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def main():
    print("--- LOADING MUSICDNA MODELS ---")

    with open(
        MODEL_DIR / "model_config.json",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    assert config["sklearn_version"] == sklearn.__version__

    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    pca = joblib.load(MODEL_DIR / "pca.joblib")
    kmeans = joblib.load(MODEL_DIR / "kmeans.joblib")
    recommender = joblib.load(MODEL_DIR / "recommender.joblib")

    track_ids = np.load(MODEL_DIR / "track_ids.npy", allow_pickle=False)

    print("Scaler loaded successfully.")
    print("PCA loaded successfully.")
    print("K-Means loaded successfully.")
    print("Recommender loaded successfully.")
    print("Track IDs loaded successfully.")

    print("\n--- MODEL VERIFICATION ---")

    assert scaler.n_features_in_ == config["original_features"]
    assert pca.n_components_ == config["pca_components"]
    assert pca.n_features_in_ == scaler.n_features_in_

    assert kmeans.n_features_in_ == config["clustering_components"]
    assert kmeans.n_clusters == config["number_of_clusters"]

    assert recommender.n_features_in_ == config["recommendation_components"]
    assert recommender.metric == config["recommendation_metric"]

    assert recommender.n_samples_fit_ == len(track_ids)
    assert len(track_ids) == config["indexed_tracks"]
    assert len(np.unique(track_ids)) == len(track_ids)
    assert track_ids.dtype == np.int64

    print("Model version:", config["model_version"])
    print("Input features:", scaler.n_features_in_)
    print("PCA components:", pca.n_components_)
    print("Clusters:", kmeans.n_clusters)
    print("Recommendation metric:", recommender.metric)
    print("Indexed tracks:", len(track_ids))
    print("Track ID dtype:", track_ids.dtype)

    print("\nAll model verification checks passed.")

    print("\n--- MODEL INFERENCE TEST ---")

    feature_columns = pd.MultiIndex.from_tuples(
        [tuple(column) for column in config["feature_columns"]],
        names=["feature", "statistics", "number"]
    )

    features = pd.read_csv(
        PROJECT_ROOT / "data/raw/fma/fma_metadata/features.csv",
        header=[0, 1, 2],
        index_col=0
    )

    query_id = int(track_ids[0])

    query_features = features.loc[
        [query_id], feature_columns
    ].astype(np.float32)

    query_scaled = scaler.transform(query_features)
    query_pca = pca.transform(query_scaled)

    query_cluster = kmeans.predict(
        query_pca[:, :config["clustering_components"]]
    )[0]

    distances, indices = recommender.kneighbors(
        query_pca[:, :config["recommendation_components"]],
        n_neighbors=11
    )

    recommendations = pd.DataFrame({
        "track_id": track_ids[indices[0]],
        "similarity": 1 - distances[0]
    })

    recommendations = recommendations[
        recommendations["track_id"] != query_id
    ].head(10)

    assert query_features.shape == (1, 518)
    assert query_pca.shape == (1, 518)
    assert query_cluster in range(config["number_of_clusters"])
    assert len(recommendations) == 10
    assert recommendations["track_id"].is_unique
    assert np.isfinite(recommendations["similarity"]).all()

    print("Query track ID:", query_id)
    print("Input shape:", query_features.shape)
    print("PCA output shape:", query_pca.shape)
    print("Predicted cluster:", query_cluster)

    print("\n--- RECOMMENDED TRACKS ---")
    print(recommendations.round(4).to_string(index=False))

    print("\nModel inference test passed.")


if __name__ == "__main__":
    main()
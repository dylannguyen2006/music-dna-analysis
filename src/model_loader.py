import json
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


class ModelLoader:

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = Path(model_dir)

        self.config = None
        self.scaler = None
        self.pca = None
        self.kmeans = None
        self.recommender = None
        self.track_ids = None

    def load(self):
        with open(
            self.model_dir / "model_config.json",
            encoding="utf-8"
        ) as file:
            self.config = json.load(file)

        self.scaler = joblib.load(
            self.model_dir / "scaler.joblib"
        )

        self.pca = joblib.load(
            self.model_dir / "pca.joblib"
        )

        self.kmeans = joblib.load(
            self.model_dir / "kmeans.joblib"
        )

        self.recommender = joblib.load(
            self.model_dir / "recommender.joblib"
        )

        self.track_ids = np.load(
            self.model_dir / "track_ids.npy",
            allow_pickle=False
        )

        return self


if __name__ == "__main__":
    models = ModelLoader().load()

    print("--- MUSICDNA MODEL LOADER ---")
    print("Model version:", models.config["model_version"])
    print("Input features:", models.scaler.n_features_in_)
    print("PCA components:", models.pca.n_components_)
    print("Clusters:", models.kmeans.n_clusters)
    print("Recommendation metric:", models.recommender.metric)
    print("Indexed tracks:", len(models.track_ids))

    print("\nAll models loaded successfully.")
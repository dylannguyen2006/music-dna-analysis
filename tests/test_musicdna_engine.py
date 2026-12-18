import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from musicdna_engine import MusicDNAEngine


class TestMusicDNAEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = MusicDNAEngine()
        cls.query_id = 2

    def test_track_analysis(self):

        result = self.engine.analyze_track(
            self.query_id
        )

        self.assertEqual(
            result["track"]["track_id"],
            self.query_id
        )

        self.assertIn("audio_profile", result)

    def test_audio_feature_dimensions(self):

        features = self.engine.get_track_features(
            self.query_id
        )

        self.assertEqual(features.shape, (1, 518))
        self.assertTrue(np.isfinite(features).all())

    def test_cluster_prediction(self):

        result = self.engine.analyze_track(
            self.query_id
        )

        profile = result["audio_profile"]

        self.assertIn(profile["cluster_id"], [0, 1])

        self.assertGreaterEqual(
            profile["distance_to_centroid"], 0
        )

    def test_recommendation_count(self):

        result = self.engine.recommend_tracks(
            self.query_id,
            n=10
        )

        self.assertEqual(len(result), 10)

    def test_original_track_excluded(self):

        result = self.engine.recommend_tracks(
            self.query_id,
            n=10
        )

        self.assertNotIn(
            self.query_id,
            result["track_id"].tolist()
        )

    def test_recommendation_ranking(self):

        result = self.engine.recommend_tracks(
            self.query_id,
            n=10
        )

        self.assertTrue(
            result["similarity"].is_monotonic_decreasing
        )

    def test_similarity_range(self):

        result = self.engine.recommend_tracks(
            self.query_id,
            n=10
        )

        scores = result["similarity"]

        self.assertTrue(np.isfinite(scores).all())

        self.assertTrue(
            scores.between(-1.000001, 1.000001).all()
        )

    def test_recommendation_metadata(self):

        result = self.engine.recommend_tracks(
            self.query_id,
            n=10
        )

        columns = [
            "track_id",
            "title",
            "artist",
            "genre",
            "similarity"
        ]

        self.assertEqual(
            result.columns.tolist(),
            columns
        )

        self.assertFalse(
            result[columns].isna().any().any()
        )

        self.assertTrue(result["track_id"].is_unique)

    def test_invalid_track_id(self):

        with self.assertRaises(KeyError):
            self.engine.analyze_track(-1)

    def test_invalid_recommendation_count(self):

        with self.assertRaises(ValueError):
            self.engine.recommend_tracks(
                self.query_id,
                n=0
            )

    def test_complete_music_dna(self):

        result = self.engine.get_music_dna(
            self.query_id,
            n=5
        )

        self.assertIn("track", result)
        self.assertIn("audio_profile", result)
        self.assertIn("recommendations", result)

        self.assertEqual(
            len(result["recommendations"]), 5
        )


if __name__ == "__main__":
    unittest.main()
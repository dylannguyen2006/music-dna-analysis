import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from metadata_service import MetadataService


class TestMetadataService(unittest.TestCase):

    def setUp(self):

        columns = pd.MultiIndex.from_tuples([
            ("track", "title"),
            ("artist", "name"),
            ("track", "genre_top")
        ])

        self.tracks = pd.DataFrame(
            [
                ["Food", "AWOL", "Hip-Hop"],
                ["In the Dark", "BrokeMC", "Hip-Hop"],
                ["Blue Real Talk", "K. Sparks", "Hip-Hop"]
            ],
            index=[2, 7492, 149953],
            columns=columns
        )

        self.service = MetadataService(self.tracks)

    def test_get_track(self):

        track = self.service.get_track(2)

        self.assertEqual(track["track_id"], 2)
        self.assertEqual(track["title"], "Food")
        self.assertEqual(track["artist"], "AWOL")
        self.assertEqual(track["genre"], "Hip-Hop")

    def test_unknown_track(self):

        with self.assertRaises(KeyError):
            self.service.get_track(999999)

    def test_duplicate_track_ids(self):

        duplicate_tracks = pd.concat([
            self.tracks,
            self.tracks.iloc[[0]]
        ])

        with self.assertRaises(ValueError):
            MetadataService(duplicate_tracks)

    def test_enrich_recommendations(self):

        recommendations = pd.DataFrame({
            "track_id": [7492, 149953],
            "similarity": [0.5768, 0.5729]
        })

        result = self.service.enrich_recommendations(
            recommendations
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["title"], "In the Dark")
        self.assertEqual(result.iloc[1]["artist"], "K. Sparks")

    def test_recommendation_order_preserved(self):

        recommendations = pd.DataFrame({
            "track_id": [149953, 7492],
            "similarity": [0.9, 0.8]
        })

        result = self.service.enrich_recommendations(
            recommendations
        )

        self.assertEqual(
            result["track_id"].tolist(),
            [149953, 7492]
        )

    def test_similarity_preserved(self):

        recommendations = pd.DataFrame({
            "track_id": [7492, 149953],
            "similarity": [0.5768, 0.5729]
        })

        result = self.service.enrich_recommendations(
            recommendations
        )

        self.assertEqual(
            result["similarity"].tolist(),
            recommendations["similarity"].tolist()
        )


if __name__ == "__main__":
    unittest.main()
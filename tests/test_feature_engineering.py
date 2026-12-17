import unittest
import pandas as pd

from src.feature_engineering import engineer_features


class TestFeatureEngineering(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "genre": [
                "East Coast Rap",
                "House",
                "Neo-Soul",
                "French Pop",
                "Unknown Genre"],
            "release_year": [2023, 2020, 2018, 1999, 2025]})

    def test_genre_mapping(self):
        result = engineer_features(self.df)
        expected = [
            "Hip-Hop/Rap",
            "Electronic/Dance",
            "R&B/Soul",
            "Pop",
            "Other"]

        self.assertEqual(result["genre_group"].tolist(), expected)

    def test_release_decade(self):
        result = engineer_features(self.df)
        self.assertEqual(result["release_decade"].tolist(), [2020, 2020, 2010, 1990, 2020])

    def test_original_genre_preserved(self):
        result = engineer_features(self.df)

        self.assertEqual(result["genre"].tolist(), self.df["genre"].tolist())

    def test_input_not_modified(self):
        original = self.df.copy(deep=True)
        engineer_features(self.df)

        pd.testing.assert_frame_equal(self.df, original)


if __name__ == "__main__":
    unittest.main()
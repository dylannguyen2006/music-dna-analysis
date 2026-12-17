import unittest
import pandas as pd

from src.music_profile import (
    validate_input,
    calculate_basic_stats,
    calculate_genre_diversity,
    generate_music_profile)


class TestMusicProfile(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "track_id": ["1", "2", "3", "4"],
            "artist_name": ["A", "B", "A", "C"],
            "genre_group": ["Pop", "Pop", "Rap", "Rap"],
            "duration_min": [3.0, 4.0, 3.5, 4.5],
            "release_year": [2020, 2022, 2024, 2025]})

        self.artists_df = pd.DataFrame({
            "track_id": ["1", "2", "3", "4"],
            "artist_id": ["101", "102", "101", "103"],
            "artist_name": ["A", "B", "A", "C"]})

    def test_valid_input(self):
        validate_input(self.df, self.artists_df)

    def test_basic_stats(self):
        stats = calculate_basic_stats(self.df)

        self.assertEqual(stats["total_tracks"], 4)
        self.assertEqual(stats["unique_tracks"], 4)
        self.assertEqual(stats["unique_genres"], 2)
        self.assertEqual(stats["average_duration_min"], 3.75)

    def test_genre_diversity(self):
        diversity = calculate_genre_diversity(self.df)

        self.assertEqual(diversity["num_genres"], 2)
        self.assertAlmostEqual(
            diversity["diversity_score"], 100.0)

    def test_empty_playlist(self):
        empty_df = self.df.iloc[0:0]

        with self.assertRaises(ValueError):
            validate_input(empty_df, self.artists_df)

    def test_duplicate_tracks(self):
        duplicate_df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True)

        with self.assertRaises(ValueError):
            validate_input(duplicate_df, self.artists_df)

    def test_invalid_duration(self):
        self.df.loc[0, "duration_min"] = -5
        with self.assertRaises(ValueError):
            validate_input(self.df, self.artists_df)

    def test_missing_columns(self):
        invalid_df = self.df.drop(columns=["genre_group"])

        with self.assertRaises(ValueError):
            validate_input(invalid_df, self.artists_df)

    def test_mismatched_artist_data(self):
        self.artists_df.loc[0, "track_id"] = "999"

        with self.assertRaises(ValueError):
            validate_input(self.df, self.artists_df)

    def test_single_genre(self):
        self.df["genre_group"] = "Pop"

        diversity = calculate_genre_diversity(self.df)

        self.assertEqual(diversity["num_genres"], 1)
        self.assertEqual(diversity["diversity_score"], 0.0)
        self.assertEqual(diversity["effective_genres"], 1.0)

    def test_missing_release_years(self):
        self.df["release_year"] = None

        with self.assertRaises(ValueError):
            validate_input(self.df, self.artists_df)

    def test_generate_music_profile(self):
        profile = generate_music_profile(
            self.df, self.artists_df
        )

        expected_sections = {
            "basic_stats",
            "genre_profile",
            "artist_profile",
            "genre_diversity",
            "release_profile"
        }

        self.assertEqual(
            set(profile.keys()), expected_sections
        )

        self.assertEqual(
            profile["basic_stats"]["total_tracks"], 4
        )

        self.assertEqual(
            profile["artist_profile"]["track_count"].max(), 2
        )


if __name__ == "__main__":
    unittest.main()
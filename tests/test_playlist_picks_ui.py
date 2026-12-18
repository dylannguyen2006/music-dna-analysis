"""Exercise Streamlit with a tiny catalog and no calls to Apple Music."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.music_profile import generate_music_profile
from src.playlist_picks_ui import pick_row
from src.playlist_recommendations import recommend_playlist


ROOT = Path(__file__).resolve().parents[1]
URL = "https://music.apple.com/us/playlist/example/pl.test"
PICKS = "You Might Also Like"


def analysis(count=2):
    tracks = pd.DataFrame({
        "track_id": ["01", "02"], "artist_name": ["Gió", "Gió"],
        "track_name": ["Rừng", "Núi"], "duration_ms": [200000, 220000],
        "duration_min": [3.33, 3.67], "genre_group": ["Pop", "Pop"],
        "release_year": [2020, 2022],
    }).head(count)
    artists = tracks[["track_id", "artist_name"]].assign(artist_id="a")
    return dict(tracks=tracks, artists=artists, profile=generate_music_profile(tracks, artists))


def make_catalog(path):
    tables = {
        "artist": {"id": [1], "gid": ["a1"], "name": ["Gió"]},
        "artist_alias": {"artist": [1], "name": ["Wind"]},
        "artist_credit_name": {"artist": [1], "artist_credit": [9], "name": ["Gió"]},
        "artist_credit": {"id": [9], "name": ["Gió"]},
        "recording": {
            "id": [1, 2, 3], "gid": ["r1", "r2", "r3"], "name": ["Rừng", "Núi", "Biển"],
            "length": [200000, 220000, 180000], "artist_credit": [9, 9, 9],
            "video": [False, False, False],
        },
        "isrc": {"recording": [3], "isrc": ["CODE"]},
    }
    for name, data in tables.items():
        pd.DataFrame(data).to_parquet(path / f"{name}.parquet", index=False)


class TestPlaylistPicksUI(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, MUSICDNA_CATALOG=str(self.folder)))
        self.app = AppTest.from_file(
            str(ROOT / "pages/1_Playlist_DNA.py"), default_timeout=15
        ).run()
        self.assertFalse(self.app.exception)
        self.pipeline = self.enterContext(patch("pipeline.run_pipeline", return_value=analysis()))
        self.engine = self.enterContext(patch(
            "src.playlist_picks_ui.recommend_playlist", wraps=recommend_playlist
        ))

    def submit(self, url=URL):
        self.app.text_input[0].set_value(url)
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)

    def tab(self, name):
        self.app.session_state["playlist_view"] = name
        self.app.run()
        self.assertFalse(self.app.exception)

    def test_catalog_runs_only_when_requested_and_once_per_setting(self):
        make_catalog(self.folder)
        self.submit()
        self.engine.assert_not_called()
        self.tab(PICKS)
        self.assertIn("Biển", self.app.html[0].value)
        self.assertIn("2 matched titles", self.app.html[0].value)
        self.assertEqual(self.engine.call_args.kwargs["versions"], "prefer")
        self.tab("All Tracks")
        self.assertEqual(len(self.app.download_button), 1)
        self.tab(PICKS)
        self.engine.assert_called_once()
        self.pipeline.assert_called_once_with(URL)

    def test_short_playlist_can_opt_into_single_title_matches(self):
        make_catalog(self.folder)
        self.pipeline.return_value = analysis(1)
        self.submit()
        self.tab(PICKS)
        self.assertIn("No new tracks", self.app.info[0].value)
        self.app.toggle[0].set_value(True).run()
        self.assertIn("Biển", self.app.html[0].value)
        self.tab("Overview")
        self.tab(PICKS)
        self.assertTrue(self.app.toggle[0].value)
        self.assertEqual(self.engine.call_count, 2)

    def test_new_playlist_replaces_old_results(self):
        make_catalog(self.folder)
        self.submit()
        self.tab(PICKS)
        self.assertIn("Biển", self.app.html[0].value)
        self.pipeline.return_value = analysis(1)
        self.submit(URL + "2")
        self.assertEqual(self.app.session_state["playlist_view"], "Overview")
        self.tab(PICKS)
        self.assertFalse(self.app.html)
        self.assertEqual(self.engine.call_count, 2)

    def test_invalid_url_clears_previous_results(self):
        self.submit()
        self.submit("https://example.com/playlist/test")
        self.assertTrue(self.app.error)
        self.assertFalse(self.app.tabs)
        self.pipeline.assert_called_once()

    def test_missing_catalog_keeps_playlist_available_and_allows_retry(self):
        self.submit()
        self.tab(PICKS)
        self.assertIn("local MusicBrainz catalog", self.app.info[0].value)
        self.tab("All Tracks")
        self.assertEqual(len(self.app.dataframe[0].value), 2)
        make_catalog(self.folder)
        self.tab(PICKS)
        self.assertIn("Biển", self.app.html[0].value)

    def test_text_and_search_links_are_encoded(self):
        row = pick_row(1, dict(
            title="<demo> & +", artist_credit="Gió", duration_ms=185100,
            recording_mbid="r3", reason="A & B", version_hint="mix", credit_review=True,
        ))
        self.assertIn("&lt;demo&gt; &amp; +", row)
        self.assertIn("term=%3Cdemo%3E+%26+%2B+Gi%C3%B3", row)
        self.assertIn("musicbrainz.org/recording/r3", row)
        self.assertIn("Version uncertain", row)
        self.assertIn("3:05", row)

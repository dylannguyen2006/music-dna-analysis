"""End-to-end tests using a small, synthetic MusicBrainz snapshot."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.artist_network import build_network, match_summary, rank_artists
from src.artist_network_ui import artist_row, network_chart
from src.music_profile import generate_music_profile
from src.playlist_recommendations import version_hint


ROOT = Path(__file__).resolve().parents[1]


def write_catalog(folder):
    def save(table, columns, rows):
        pd.DataFrame(rows, columns=columns.split()).to_parquet(
            folder / f"{table}.parquet", index=False
        )

    names = {
        1: "Gió", 2: "Moon", 3: "Min", 4: "Mây", 5: "별빛", 6: "Dawn",
        7: "An", 8: "Trăng", 9: "Lá", 10: "Guest", 11: "No Match",
        12: "Various Artists", 13: "Sóng",
    }
    save("artist", "id gid name", [(i, f"a{i}", n) for i, n in names.items()])
    save("artist_alias", "artist name", [(1, "Wind"), (9, "Leaf")])
    credits = {
        1: [1], 2: [2], 3: [3], 4: [1, 4, 4], 5: [2, 4], 6: [1, 5],
        7: [3, 6], 8: [1, 7], 9: [1, 8], 10: [1, 9], 11: [1, 10],
        12: [1, 11], 13: [1, 12], 14: [1, 2, 13], 15: [1, 2],
        16: [1, 2, 3, 4, 5, 6, 7],
    }
    save("artist_credit_name", "artist artist_credit name",
         [(i, c, names[i]) for c, ids in credits.items() for i in ids])
    save("artist_credit", "id name",
         [(c, " & ".join(names[i] for i in ids)) for c, ids in credits.items()])
    records = [
        (1, "Rừng"), (1, "Mưa"), (2, "Sea"), (2, "Sky"), (3, "Cloud"),
        (4, "Mùa hè"), (4, "MÙA HÈ"), (4, "Thu"), (5, "Winter"),
        (6, "Shine"), (6, "Spring"), (6, "Breeze"), (6, "Fall"),
        (7, "Glow"), (8, "Video"), (8, "Clip"), (8, "Sky (inst.)"),
        (8, "Rừng"), (8, "Edit (DJ radio edit)"), (8, "Missing time"),
        (8, "As Long As You Love Me (Audien dubstep edit)"),
        (9, "Together"), (10, "Autumn"), (11, "Outro"), (12, "Duet"),
        (13, "Collection"), (14, "Trio"), (15, "Old friends"), (16, "Ensemble"),
    ]
    save("recording", "gid artist_credit name video length", [
        (f"r{i}", c, title, title == "Video",
         {"Clip": 29999, "Missing time": None}.get(title, 200000))
        for i, (c, title) in enumerate(records)
    ])


def playlist():
    songs = ["Rừng (feat. Guest)", "Mưa", "Sea", "Sky", "Cloud", "Unknown", "Extra"]
    names = ["Wind", "Wind", "Moon", "Moon", "Min", "Leaf", "No Match"]
    tracks = pd.DataFrame({
        "track_id": list(map(str, range(7))), "track_name": songs, "artist_name": names,
        "duration_min": 3.2, "genre_group": "Pop", "release_year": 2024,
    })
    credits = tracks[["track_id", "artist_name"]].assign(artist_id=names)
    return tracks, credits


class TestArtistNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.directory = Path(tmp.name)
        write_catalog(cls.directory)
        cls.graph = build_network(*playlist(), directory=cls.directory)

    def test_reach_outranks_many_songs_with_one_seed(self):
        rows = rank_artists(self.graph)
        self.assertEqual([r["artist"] for r in rows], ["Mây", "Sóng", "별빛", "Trăng"])
        self.assertEqual(rows[0]["connections"], [(1, 2), (2, 1)])
        self.assertEqual(rows[0]["shared_titles"], 3)

    def test_playlist_first_can_surface_a_partner_outside_the_top_ten(self):
        graph = {
            "seeds": {1: ("A", 20), 2: ("B", 4), 3: ("C", 3)},
            "neighbors": {str(i): {"name": str(i), "edges": {
                2: {"sun": ("Sun", "s")}, 3: {"moon": ("Moon", "m")},
            }} for i in range(12)},
        }
        graph["neighbors"]["solo"] = {"name": "D", "edges": {1: {"song": ("Song", "r")}}}
        reach = rank_artists(graph)
        self.assertNotIn("solo", [r["mbid"] for r in reach])
        personal = rank_artists(graph, playlist_first=True)
        self.assertEqual(personal[0]["mbid"], "solo")
        self.assertEqual(len({row["mbid"] for row in personal}), 10)
        self.assertEqual(rank_artists(graph), reach)

    def test_one_partner_per_round_and_best_pair_first(self):
        graph = dict(self.graph, seeds={**self.graph["seeds"], 1: ("Wind", 8)})
        rows = rank_artists(graph, playlist_first=True)
        self.assertEqual([r["artist"] for r in rows], ["별빛", "Mây", "Sóng", "Trăng"])
        self.assertEqual([r["connections"][0][0] for r in rows], [1, 2, 1, 1])
        self.assertEqual(rank_artists(graph, playlist_first=True, limit=1), rows[:1])

    def test_song_chart_and_link_follow_selecting_artist(self):
        rows = rank_artists(self.graph, playlist_first=True)
        first = rows[0]
        self.assertEqual(first["connections"], [(2, 1), (1, 2)])
        self.assertEqual(first["example_title"], "Winter")
        self.assertEqual(first["recording_mbid"], "r8")
        chart = network_chart(rows, self.graph["seeds"])
        self.assertEqual(chart.data[0].node.label[0], "Moon")
        html = artist_row(1, first, self.graph["seeds"])
        self.assertIn("Winter+M%C3%A2y+Moon", html)
        self.assertIn("/recording/r8", html)

    def test_playlist_order_is_deterministic_with_focus_and_threshold(self):
        rev = dict(self.graph, neighbors=dict(reversed(self.graph["neighbors"].items())))
        for minimum in (1, 2):
            original = rank_artists(self.graph, min_hits=minimum, playlist_first=True)
            self.assertEqual(original, rank_artists(rev, min_hits=minimum, playlist_first=True))
            self.assertEqual("Dawn" in [r["artist"] for r in original], minimum == 1)
        self.assertEqual(rank_artists(rev, focus=2), rank_artists(rev, focus=2, playlist_first=True))
        self.assertEqual(rank_artists(rev, min_hits=5, playlist_first=True), [])

    def test_summary_distinguishes_threshold_from_top_list(self):
        graph = dict(self.graph, seeds={**self.graph["seeds"], 1: ("Wind", 8)})
        picks = rank_artists(graph, playlist_first=True, limit=1)
        info = {r["Playlist artist"]: r for r in match_summary(graph, picks)}
        self.assertEqual(info["Wind"]["In picks"], 1)
        self.assertEqual(info["Moon"]["Status"], "Outside current picks")
        self.assertEqual(info["Moon"]["Collaborators"], 2)
        self.assertEqual(info["Min"]["Status"], "Below title threshold")
        self.assertEqual(info["Leaf"]["Status"], "No title match")

    def test_summary_distinguishes_empty_results_from_missing_artist(self):
        graph = dict(self.graph, neighbors={}, matches=[
            ("Wind", 2, "Supported", 1), ("Other", 2, "Review", None),
            ("Absent", 1, "No match", None),
        ])
        self.assertEqual([r["Status"] for r in match_summary(graph, [])],
                         ["No eligible collaborators", "Ambiguous artist", "No name match"])

    def test_dubstep_edit_only_flags_suffixes(self):
        title = "As Long As You Love Me (Audien dubstep edit)"
        self.assertEqual(version_hint(title), ("as long as you love me", "dubstep edit"))
        self.assertEqual(version_hint("Dubstep Edit"), ("dubstep edit", ""))
        self.assertNotIn("a7", self.graph["neighbors"])

    def test_empty_tab_still_explains_playlist_matches(self):
        tracks, artists = playlist()
        tracks["track_name"] = "Absent song"
        results = dict(tracks=tracks, artists=artists, profile=generate_music_profile(tracks, artists))
        app = AppTest.from_file(str(ROOT / "pages/1_Playlist_DNA.py"), default_timeout=15).run()
        with patch.dict(os.environ, MUSICDNA_CATALOG=str(self.directory)), \
                patch("pipeline.run_pipeline", return_value=results):
            app.text_input[0].set_value("https://music.apple.com/us/playlist/demo/pl.test")
            app.button[0].click().run()
            app.session_state["playlist_view"] = "New Artists"
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("No eligible collaborators", app.info[0].value)
            self.assertEqual(set(app.dataframe[0].value["Status"]), {"No title match"})
            self.assertFalse(app.radio)

    def test_same_title_or_credit_only_counts_once(self):
        by_name = {row["artist"]: row for row in rank_artists(self.graph)}
        self.assertEqual(by_name["Sóng"]["shared_titles"], 1)
        self.assertEqual(by_name["Mây"]["shared_titles"], 3)
        self.assertEqual(len(self.graph["neighbors"]["a4"]["edges"][1]), 2)

    def test_known_alias_guest_unconfirmed_and_placeholder_are_excluded(self):
        ids = set(self.graph["neighbors"])
        self.assertFalse(ids.intersection({"a1", "a2", "a3", "a9", "a10", "a11", "a12"}))

    def test_unsuitable_recordings_do_not_create_edges(self):
        self.assertNotIn("a7", self.graph["neighbors"])
        self.assertNotIn(2, self.graph["neighbors"]["a5"]["edges"])

    def test_no_shared_titles_means_no_matches(self):
        tracks, artists = playlist()
        tracks["track_name"] = "Absent song"
        graph = build_network(tracks, artists, self.directory)
        self.assertEqual(rank_artists(graph, min_hits=1), [])

    def test_focus_example_belongs_to_artist(self):
        row = rank_artists(self.graph, focus=2, limit=1)[0]
        self.assertEqual(row["connections"], [(2, 1)])
        self.assertEqual(row["example_title"], "Winter")

    def test_one_title_needs_opt_in(self):
        self.assertEqual(rank_artists(self.graph, focus=3), [])
        rows = rank_artists(self.graph, focus=3, min_hits=1)
        self.assertEqual([r["artist"] for r in rows], ["Dawn"])

    def test_duplicate_playlist_title_is_not_two_matches(self):
        tracks, artists = playlist()
        tracks.loc[1, "track_name"] = "Rừng"
        graph = build_network(tracks, artists, self.directory)
        self.assertEqual(graph["seeds"][1][1], 1)
        self.assertEqual(rank_artists(graph, focus=1), [])

    def test_chart_weights_and_escaping(self):
        rows = rank_artists(self.graph)
        seeds = self.graph["seeds"]
        chart = network_chart(rows, seeds)
        self.assertEqual(sorted(chart.data[0].link.value), [1, 1, 1, 1, 2, 4])
        row = dict(rows[0], artist="<name> & more")
        self.assertIn("&lt;name&gt; &amp; more", artist_row(1, row, seeds))

    def test_tab_is_lazy_cached_and_cleared_on_resubmit(self):
        tracks, artists = playlist()
        results = dict(tracks=tracks, artists=artists, profile=generate_music_profile(tracks, artists))
        app = AppTest.from_file(str(ROOT / "pages/1_Playlist_DNA.py"), default_timeout=15).run()
        with patch.dict(os.environ, MUSICDNA_CATALOG=str(self.directory)), \
                patch("pipeline.run_pipeline", return_value=results), \
                patch("src.artist_network_ui.build_network", wraps=build_network) as load:
            app.text_input[0].set_value("https://music.apple.com/us/playlist/demo/pl.test")
            app.button[0].click().run()
            load.assert_not_called()
            app.session_state["playlist_view"] = "New Artists"
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("Mây", app.html[0].value)
            self.assertEqual(app.radio[0].value, "Playlist first")
            self.assertIn("Winter", app.html[0].value)
            app.radio[0].set_value("Most connections").run()
            self.assertNotIn("Winter", app.html[0].value)
            self.assertEqual(len(app.dataframe[0].value), 5)
            app.toggle[0].set_value(True).run()
            self.assertIn("Dawn", app.html[0].value)
            app.selectbox[0].select(2).run()
            self.assertIn("Winter", app.html[0].value)
            self.assertNotIn("Dawn", app.html[0].value)
            load.assert_called_once()
            app.text_input[0].set_value("https://music.apple.com/us/playlist/new/pl.test2")
            app.button[0].click().run()
            app.session_state["playlist_view"] = "New Artists"
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(load.call_count, 2)
            self.assertFalse(app.toggle[0].value)
            self.assertEqual(app.radio[0].value, "Playlist first")

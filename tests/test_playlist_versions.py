"""Tests for the version preference in MusicDNA. No external catalog needed."""

import unittest

from src.playlist_recommendations import choose, compare_picks, title_key, version_hint


def rank(names, *, known="Already here", policy="prefer", limit=10):
    # Equal artist weights. The position in names determines duration proximity.
    pool = {}
    for i, name in enumerate([known, *names]):
        pool[str(i)] = {
            "title": name, "key": title_key(name), "credit": "Artist",
            "seeds": {"a"}, "codes": set(), "duration_ms": 200000 + 1000 * i,
        }
    existing = {title_key(known)}
    picks, stats = choose(
        pool, {"a": "Artist"}, {"a": existing}, existing, 200000, limit, 1, versions=policy
    )
    return [item["title"] for item in picks], stats


class TestPlaylistVersions(unittest.TestCase):
    def test_observed_titles(self):
        for title, category in [
            ("open arms [nightcore]", "nightcore"),
            ("Love Me Harder (DJ Class remix)", "remix"),
            ("Stay (W&W & AXMO remix)", "remix"),
            ("Remember Me - Sky Tour 2019", "live/tour"),
        ]:
            with self.subTest(title=title):
                self.assertEqual(version_hint(title)[1], category)

    def test_ordinary_titles_are_untagged(self):
        for title in ["Live Forever", "Remix", "Tự Sự", "KPI", "I Live", "Live and Let Die"]:
            self.assertEqual(version_hint(title), (title_key(title), ""))

    def test_stacked_suffix_and_feature(self):
        self.assertEqual(version_hint("Hạ (feat. Gió) (Remix) [Nightcore]")[0], "hạ")

    def test_previous_ranking_still_available(self):
        titles = ["X (remix)", "Y"]
        self.assertEqual(rank(titles, policy="any", limit=1)[0], ["X (remix)"])
        self.assertEqual(rank(titles, limit=1)[0], ["Y"])

    def test_sibling_versions_are_suppressed(self):
        self.assertEqual(rank(["X [nightcore]", "X", "X (remix)", "Y"])[0], ["X", "Y"])

    def test_existing_base_or_variant(self):
        self.assertEqual(rank(["X (Remix)", "Z"], known="X")[0], ["Z"])
        self.assertEqual(rank(["X", "Z"], known="X - Live")[0], ["Z"])

    def test_fallback_and_cap(self):
        titles, stats = rank(["X (Remix)", "Y", "Z [nightcore]"])
        self.assertEqual(titles, ["Y", "X (Remix)"])
        self.assertEqual(stats["tagged_picks"], 1)
        self.assertEqual(stats["distinct_picked_seeds"], 1)

    def test_named_mix_and_tour(self):
        for title in ["Remember Me (SlimV Mix)", "Remember Me [SlimV MIX]", "Remember Me - SlimV mix"]:
            self.assertEqual(version_hint(title), ("remember me", "mix"))
        self.assertEqual(rank(["Remember Me (SlimV Mix)", "Other"], limit=1)[0], ["Other"])
        self.assertEqual(rank(["Remember Me (SlimV Mix)"], known="Remember Me - Sky Tour 2019")[0], [])

    def test_named_radio_edit(self):
        for track in ("California Gurls (MSTRKRFT radio edit)",
                      "California Gurls [RADIO EDIT]", "California Gurls - DJ Radio Edit"):
            self.assertEqual(version_hint(track), ("california gurls", "radio edit"))

    def test_instrumental_abbreviations(self):
        for track in ("Gone (inst.)", "Gone [INST]", "Gone - Inst. Ver.", "Gone (Instrumental)"):
            self.assertEqual(version_hint(track), ("gone", "instrumental"))

    def test_prefer_unmarked_versions_but_keep_fallback(self):
        for base, edit in [("California Gurls", "California Gurls (MSTRKRFT radio edit)"),
                           ("Gone", "Gone (inst.)")]:
            with self.subTest(edit=edit):
                self.assertEqual(rank([edit, base])[0], [base])
                self.assertEqual(rank([edit], known=base)[0], [])
                self.assertEqual(rank([base], known=edit)[0], [])
                self.assertEqual(rank([edit, base], policy="any", limit=1)[0], [edit])
                picks, stats = rank([edit])
                self.assertEqual(picks, [edit])
                self.assertEqual(stats["tagged_picks"], 1)

    def test_unmarked_titles_keep_their_identity(self):
        for title in ["Radio Edit", "Inst.", "Instinct", "Song (Instinct)",
                      "50/50", "Tears / I Just Might / bye"]:
            self.assertEqual(version_hint(title), (title_key(title), ""))

    def test_original_mix(self):
        self.assertEqual(version_hint("Tự Sự (Original Mix)"), ("tự sự", ""))
        self.assertEqual(version_hint("Into the Mix"), ("into the mix", ""))
        self.assertEqual(version_hint("Song (feat. Little Mix)"), ("song", ""))

    def test_mashup_suffix(self):
        self.assertEqual(version_hint("X (DJ Mash-Up)"), ("x", "mashup"))
        self.assertEqual(version_hint("X [mashup]"), ("x", "mashup"))

    def test_credit_review_only(self):
        for credit, flagged in [("Ariana Grande vs. Bruno Mars", True), ("A VS B", True),
                                ("A & B", False), ("Travis Scott", False)]:
            pool = {key: dict(title=key, key=key, seeds={"a"}, codes=set(),
                              duration_ms=200000, credit=credit) for key in ("old", "new")}
            picks, stats = choose(pool, {"a": "A"}, {"a": {"old"}}, {"old"},
                                  200000, 1, 1, versions="prefer")
            self.assertEqual(picks[0]["credit_review"], flagged)
            self.assertEqual(stats["credits_to_review"], int(flagged))
            self.assertEqual(stats["tagged_picks"], 0)

    def test_recording_change_vs_title_change(self):
        def item(gid, title, *seeds):
            return dict(recording_mbid=gid, title=title, seed_mbids=seeds)

        old = [item("tour", "Remember Me - Sky Tour 2019", "s"), item("k", "KPI", "h")]
        new = [item("mix", "Remember Me (SlimV Mix)", "s", "v"), item("k", "KPI", "h"),
               item("diff", "Remember Me", "other"), item("fresh", "Forever", "b")]
        self.assertEqual(compare_picks(old, new), {
            "mix": "same title", "k": "kept", "diff": "new title", "fresh": "new title"
        })

    def test_empty(self):
        self.assertEqual(rank([])[0], [])


if __name__ == "__main__":
    unittest.main()

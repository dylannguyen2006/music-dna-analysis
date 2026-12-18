"""Render MusicBrainz recommendations for the active Apple Music analysis."""

import logging
import os
from html import escape
from pathlib import Path
from urllib.parse import quote, urlencode

import duckdb
import streamlit as st

from .playlist_recommendations import CATALOG, recommend_playlist


def pick_row(rank, item):
    """Treat titles and credits as text. Build links only on known hosts."""
    title = item["title"]
    artist = item["artist_credit"]
    minutes, seconds = divmod(item["duration_ms"] // 1000, 60)
    term = urlencode({"term": f"{title} {artist}"})
    mbid = quote(str(item["recording_mbid"]), safe="")
    reason = item["reason"].replace("(1 matched titles)", "(1 matched title)")
    notes = []
    if item["version_hint"]:
        notes.append(escape(item["version_hint"].capitalize()))
    if item["credit_review"]:
        notes.append("Version uncertain")
    badges = "".join(f"<span>{note}</span>" for note in notes)
    return f"""
        <li>
          <div class="md-rank">{rank:02d}</div>
          <div class="md-song">
            <strong>{escape(title)}</strong>{badges}
            <div>{escape(artist)} · {minutes}:{seconds:02d}</div>
          </div>
          <div class="md-why">{escape(reason)}</div>
          <div class="md-links">
            <a href="https://music.apple.com/us/search?{term}" target="_blank"
               rel="noopener noreferrer">Search Apple Music ↗</a>
            <a href="https://musicbrainz.org/recording/{mbid}" target="_blank"
               rel="noopener noreferrer">MusicBrainz ↗</a>
          </div>
        </li>"""


PICK_STYLES = """
<style>
ol.md-picks {list-style:none; padding:0; margin:0; font-size:0.94rem; line-height:1.5;}
.md-picks li {display:grid; align-items:center; gap:1rem; margin:0;
    grid-template-columns:2rem minmax(0,1.35fr) minmax(0,1fr) auto;
    border-top:1px solid #8e95b239; padding:1.1rem .3rem; overflow-wrap:anywhere;}
.md-rank {font-variant-numeric:tabular-nums; color:var(--st-primary-color,#a78bfa);}
.md-song strong {font-size:1.04rem;}
.md-song span {font-size:.75rem; border:1px solid #a78bfa77; border-radius:.5rem;
    padding:.1rem .35rem; display:inline-block; margin-left:.5rem;}
.md-song div,.md-why {opacity:.78; font-size:.9rem;}
.md-links {display:flex; flex-direction:column; gap:.32rem; text-align:right;}
.md-links a {text-decoration:none; font-size:.87rem; color:var(--st-primary-color,#a78bfa);}
.md-links a:hover {text-decoration:underline;}
@media(max-width:1050px) {
    .md-picks li {grid-template-columns:1.6rem minmax(0,1fr); gap:.35rem .7rem;}
    .md-why,.md-links {grid-column:2;}
    .md-links {flex-direction:row; gap:.3rem 1rem; flex-wrap:wrap; text-align:left;}
}
</style>
"""


def render_picks(results):
    """Keep up to two short lists per analysis, isolated to this session."""
    st.subheader("More from artists in your playlist")
    st.caption(
        "MusicDNA checks artist credits and song titles against MusicBrainz. "
        "Tracks tagged as live versions or remixes rank lower."
    )
    if results["artists"].empty:
        st.info("This playlist has no artist credits to match. Try another public playlist.")
        return

    broader = st.toggle(
        "Include artists with only one matching title",
        help="By default an artist needs at least two distinct song titles in common. "
             "One match can help on short playlists but is less reliable.",
        value=results.get("include_single_match", False), key="broader_matches",
    )
    results["include_single_match"] = broader
    min_hits = 1 if broader else 2
    cache = results.setdefault("musicbrainz_picks", {})
    if min_hits not in cache:
        directory = Path(os.environ.get("MUSICDNA_CATALOG") or CATALOG)
        try:
            with st.spinner("Matching artists and finding more recordings…"):
                cache[min_hits] = recommend_playlist(
                    results["tracks"], results["artists"], directory=directory,
                    limit=10, min_hits=min_hits, versions="prefer",
                )
        except FileNotFoundError:
            st.info(
                "Song suggestions need the local MusicBrainz catalog. "
                "Your playlist charts and CSV are still available."
            )
            with st.expander("Catalog setup"):
                st.write("Set MUSICDNA_CATALOG to the directory containing these Parquet files.")
                st.code("artist.parquet, artist_alias.parquet, artist_credit.parquet, "
                        "artist_credit_name.parquet, recording.parquet, isrc.parquet", language=None)
            return
        except (OSError, ValueError, duckdb.Error):
            logging.getLogger(__name__).exception("Could not generate MusicBrainz picks")
            st.warning("We couldn't load song suggestions. Reopen this tab to retry or view Overview.")
            return

    items, stats = cache[min_hits]
    artists = stats["seed_artists"]
    st.caption(
        f"Artist and title matches · {stats['tracks_with_title_support']:,} / "
        f"{stats['playlist_tracks']:,} tracks  ·  "
        f"{artists:,} qualifying artist{'s' if artists != 1 else ''}  ·  "
        f"{len(items)} pick{'s' if len(items) != 1 else ''}"
    )
    if not items:
        message = "Try a playlist with more songs by the same artists." if broader else (
            "Try including artists with only one matching title."
        )
        st.info("No new tracks met these criteria. " + message)
        return

    rows = "".join(pick_row(i, item) for i, item in enumerate(items, start=1))
    st.html(PICK_STYLES + '<ol class="md-picks">' + rows + "</ol>")
    st.caption(
        "Matched titles are songs in this playlist. Apple Music opens a search, "
        "so the available version may differ from the MusicBrainz recording."
    )

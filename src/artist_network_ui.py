"""Streamlit view of the active playlist's local collaboration graph."""

import logging
import os
from html import escape
from pathlib import Path
from urllib.parse import quote, urlencode

import duckdb
import plotly.graph_objects as go
import streamlit as st

from .artist_network import CATALOG, build_network, match_summary, rank_artists
from .playlist_picks_ui import PICK_STYLES


def network_chart(rows, seeds):
    """One band per pair. Keep the chart short and show the full list below."""
    shown = rows[:5]
    pairs = [(i, j, n) for j, row in enumerate(shown) for i, n in row["connections"][:2]]
    left = list(dict.fromkeys(i for i, _, _ in pairs))
    names = [seeds[i][0] for i in left] + [row["artist"] for row in shown]
    colors = ["rgba(167,139,250,0.38)", "rgba(94,216,199,0.32)"]
    figure = go.Figure(go.Sankey(
        arrangement="fixed",
        node=dict(
            label=[escape(name) for name in names],
            color=["#AB95FF"] * len(left) + ["#6BDCCE"] * len(shown),
            pad=18, thickness=9, line=dict(width=0),
            hovertemplate="%{label}<extra></extra>",
        ),
        link=dict(
            source=[left.index(i) for i, _, _ in pairs],
            target=[len(left) + j for _, j, _ in pairs],
            value=[n for _, _, n in pairs],
            color=[colors[j % 2] for _, j, _ in pairs],
            hovertemplate="%{source.label} → %{target.label}<br>Shared titles · %{value}<extra></extra>",
        ),
    ))
    figure.update_layout(
        height=max(155, 51 * max(len(shown), len(left))),
        margin=dict(l=6, r=6, t=8, b=8), font=dict(size=13),
    )
    return figure


def artist_row(rank, row, seeds):
    source = seeds[row["connections"][0][0]][0]
    song = row["example_title"]
    term = urlencode({"term": f"{song} {row['artist']} {source}"})
    recording = quote(str(row["recording_mbid"]), safe="")
    count = row["shared_titles"]
    names = ", ".join(escape(seeds[i][0]) for i, _ in row["connections"])
    return f"""
        <li>
          <div class="md-rank">{rank:02d}</div>
          <div class="md-song">
            <strong>{escape(row['artist'])}</strong>
            <div>Try “{escape(song)}” with {escape(source)}</div>
          </div>
          <div class="md-why">
            {count} shared title{'s' if count != 1 else ''} with {names}
          </div>
          <div class="md-links">
            <a href="https://music.apple.com/us/search?{term}" target="_blank"
               rel="noopener noreferrer">Search Apple Music ↗</a>
            <a href="https://musicbrainz.org/recording/{recording}" target="_blank"
               rel="noopener noreferrer">View credits ↗</a>
          </div>
        </li>"""


def _show_matches(graph, rows, minimum, focus=None):
    with st.expander("Check playlist matches"):
        st.caption(
            "Matched titles count distinct playlist songs linked to a single MusicBrainz artist. "
            "Compare all collaborators who passed the recording filters with those in the "
            "current picks. A pick can be linked to several playlist artists."
        )
        st.dataframe(match_summary(graph, rows, minimum, focus), hide_index=True, width="stretch")


def render_artist_network(results):
    st.subheader("Discover artists through collaborations")
    st.caption(
        "Explore artists outside your playlist credits who share a recording "
        "with someone in your playlist. Each suggestion includes a song to try."
    )
    if results["artists"].empty:
        st.info("This playlist has no artist credits. Try another playlist.")
        return

    if "matches" not in results.get("artist_network", {}):
        try:
            with st.spinner("Checking shared recording credits in MusicBrainz…"):
                results["artist_network"] = build_network(
                    results["tracks"], results["artists"],
                    directory=Path(os.environ.get("MUSICDNA_CATALOG") or CATALOG),
                )
        except FileNotFoundError:
            st.info("Install the local MusicBrainz catalog or set MUSICDNA_CATALOG to its Parquet directory.")
            return
        except (OSError, ValueError, duckdb.Error):
            logging.getLogger(__name__).exception("Artist network unavailable")
            st.warning("Couldn't load collaborations. Reopen this tab to retry. Overview is still available.")
            return

    graph = results["artist_network"]
    seeds = graph["seeds"]
    controls, band = st.columns([1, 2], gap="large")
    with controls:
        broader = st.toggle(
            "Allow one matching title", key="network_broader",
            value=results.get("network_broader", False),
            help="By default, each playlist artist needs two distinct matching titles. "
                 "A single title is weaker evidence.",
        )
        results["network_broader"] = broader
        minimum = 1 if broader else 2
        available = {i for node in graph["neighbors"].values()
                     for i in node["edges"] if seeds[i][1] >= minimum}
        if not available:
            if not broader and graph["neighbors"]:
                st.info("No eligible collaborators at this threshold. Try allowing one matching title.")
            else:
                st.info("No eligible collaborators found. Check playlist matches for details.")
            with band:
                _show_matches(graph, [], minimum)
            return

        options = ["all", *sorted(available, key=lambda i: (-seeds[i][1], seeds[i][0], i))]
        previous = results.get("network_focus", "all")
        if st.session_state.get("network_focus", "all") not in options:
            st.session_state.pop("network_focus", None)
        focus = st.selectbox(
            "Explore connections from", options, key="network_focus",
            index=options.index(previous) if previous in options else 0,
            format_func=lambda i: "All playlist artists" if i == "all" else seeds[i][0],
        )
        results["network_focus"] = focus
        if focus == "all":
            modes = ["Playlist first", "Most connections"]
            mode = st.radio(
                "Rank by", modes, horizontal=True, key="network_rank",
                index=modes.index(results.get("network_rank", modes[0])),
            )
            results["network_rank"] = mode
            playlist_first = mode == modes[0]
            rows = rank_artists(graph, min_hits=minimum, playlist_first=playlist_first)
            if playlist_first:
                st.caption("We start with the artists who matched the most playlist titles. "
                           "Each gets one pick per round, starting with their most frequent collaborator.")
            else:
                st.caption("Artists connected to more of your playlist artists rank first. "
                           "Distinct song titles break ties.")
        else:
            rows = rank_artists(graph, min_hits=minimum, focus=focus)
            st.caption("Ranked by distinct titles shared with the selected artist.")

    with band:
        st.caption("Playlist artists → New artists · Wider bands mean more shared titles.")
        st.plotly_chart(network_chart(rows, seeds), width="stretch", config={"displayModeBar": False})
        st.caption("Showing up to five discoveries and two connections per discovery.")

    _show_matches(graph, rows, minimum, None if focus == "all" else focus)
    st.subheader("Songs to start with")
    items = "".join(artist_row(i, row, seeds) for i, row in enumerate(rows, start=1))
    st.html(PICK_STYLES + '<ol class="md-picks">' + items + "</ol>")
    with st.expander("How MusicDNA finds these artists"):
        st.write(
            "MusicDNA uses shared MusicBrainz recording credits, including featured artists. "
            "It skips videos, recordings under 30 seconds, known playlist titles, detected "
            "alternate versions and credits with more than six artists. Repeated editions "
            "of the same title count once per pair."
        )
        st.write(
            "The playlist's known artist names, aliases and potential identity matches are "
            "excluded. Incomplete credits can still let a familiar artist through. "
            "These links describe collaborations. They do not measure audio similarity."
        )

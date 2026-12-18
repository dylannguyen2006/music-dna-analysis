import logging
import sys
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st
import plotly.express as px


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_pipeline
from src.playlist_picks_ui import render_picks
from src.artist_network_ui import render_artist_network


def is_valid_playlist_url(url):
    try:
        parsed = urlsplit(url)

        return (
            parsed.scheme == "https"
            and parsed.netloc == "music.apple.com"
            and "/playlist/" in parsed.path)

    except ValueError:
        return False


def render_overview(tracks, genres, top_artists, diversity, release):
    # Genre distribution
    st.subheader("Genre Distribution")

    genre_df = genres.rename_axis("genre").reset_index()
    col1, col2 = st.columns([2, 1])

    with col1:
        genre_fig = px.pie(
            genre_df,
            names="genre",
            values="track_count",
            hole=0.55,
            color_discrete_sequence=["#a78bfa", "#58d6c6", "#6ba6fb", "#f5b776",
                                     "#ee8fb1", "#a0c7a8", "#8072cc", "#66adc4"])
        genre_fig.update_layout(margin=dict(t=20, b=20, l=0, r=0), height=350)

        genre_fig.update_traces(textposition="inside", textinfo="percent")

        st.plotly_chart(genre_fig, width="stretch")

    with col2:
        st.dataframe(genre_df, hide_index=True, width="stretch")

    st.divider()

    # Artist analysis
    st.subheader("Top Artists")
    artist_df = top_artists.head(10)

    artist_fig = px.bar(
        artist_df,
        x="track_count",
        y="artist_name",
        orientation="h",
        color="track_count",
        color_continuous_scale="Purples",
        labels={"track_count": "Number of Tracks", "artist_name": "Artist"})

    artist_fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        coloraxis_showscale=False, margin=dict(t=10, b=10), height=360,
    )

    st.plotly_chart(
        artist_fig,
        width="stretch")

    st.divider()

    # Genre diversity
    st.subheader("Music Diversity")

    col1, col2, col3 = st.columns(3)
    col1.metric("Genre Evenness", f"{diversity['diversity_score']:.2f}%")
    col2.metric("Effective Genres", diversity["effective_genres"])
    col3.metric("Shannon Entropy", diversity["shannon_entropy"])

    st.progress(diversity["diversity_score"] / 100)

    st.caption(
        "Genre evenness measures how evenly tracks "
        "are distributed across the observed genres. "
        "A single-genre playlist is assigned 0%.")

    st.divider()

    # Release trends
    st.subheader("Music Through Time")

    col1, col2, col3 = st.columns(3)
    col1.metric("Oldest Release", release["oldest_release_year"])
    col2.metric("Newest Release", release["newest_release_year"])

    col3.metric(
        "Average Song Age",
        f"{release['average_song_age']:.2f} years")

    year_df = (
        tracks["release_year"]
        .dropna()
        .value_counts()
        .sort_index()
        .rename_axis("year")
        .reset_index(name="track_count"))

    release_fig = px.bar(
        year_df,
        x="year",
        y="track_count",
        labels={
            "year": "Release Year",
            "track_count": "Number of Tracks"},
        color_discrete_sequence=["#A78BFA"])
    release_fig.update_layout(margin=dict(t=15, b=10), height=330)

    st.plotly_chart(
        release_fig,
        width="stretch")

    st.write(
        f"**{release['recent_music_share']:.2f}%** "
        f"of tracks with known release years were released "
        f"in {release['recent_cutoff_year']} or later.")


def render_tracks(tracks):
    # Playlist explorer
    st.subheader("Explore Your Playlist")

    display_columns = [
        "track_name",
        "artist_name",
        "genre_group",
        "release_year",
        "duration_min"]

    st.dataframe(
        tracks[display_columns],
        hide_index=True,
        width="stretch")

    # Export results
    st.download_button(
        label="Download Playlist Analysis (CSV)",
        data=tracks.to_csv(index=False).encode("utf-8-sig"),
        file_name="musicdna_playlist_analysis.csv",
        mime="text/csv", on_click="ignore")

    st.caption(
        "This analysis reflects playlist composition, "
        "not actual listening history or listening frequency.")


st.title("Playlist DNA")
st.write("Paste a public Apple Music link to explore your playlist and get song suggestions.")

if "playlist_input" not in st.session_state:
    st.session_state["playlist_input"] = st.session_state.get("analyzed_url", "")

with st.form("playlist_form"):
    url_col, submit_col = st.columns([4, 1], vertical_alignment="bottom")
    playlist_url = url_col.text_input(
        "Apple Music playlist URL",
        key="playlist_input",
        placeholder="https://music.apple.com/us/playlist/...",
    )
    submitted = submit_col.form_submit_button("Analyze playlist", type="primary", width="stretch")


# Run analysis
if submitted:
    st.session_state.pop("playlist_results", None)
    st.session_state.pop("analyzed_url", None)
    st.session_state["playlist_view"] = "Overview"
    st.session_state.pop("broader_matches", None)
    st.session_state.pop("network_broader", None)
    st.session_state.pop("network_focus", None)
    st.session_state.pop("network_rank", None)
    playlist_url = playlist_url.strip()

    if not is_valid_playlist_url(playlist_url):
        st.error("Please enter a valid public Apple Music playlist URL.")

    else:
        try:
            with st.spinner(
                "Analyzing your playlist. Please wait..."
            ):
                results = run_pipeline(playlist_url)

            st.session_state["playlist_results"] = results.copy()
            st.session_state["analyzed_url"] = playlist_url

        except Exception:
            logging.getLogger(__name__).exception("Playlist analysis failed")
            st.error(
                "Unable to analyze this playlist. "
                "Please check the URL and try again.")


# Display analysis results
if "playlist_results" in st.session_state:
    results = st.session_state["playlist_results"]
    tracks = results["tracks"]
    artists = results["artists"]
    profile = results["profile"]

    basic = profile["basic_stats"]
    genres = profile["genre_profile"]
    top_artists = profile["artist_profile"]
    diversity = profile["genre_diversity"]
    release = profile["release_profile"]

    minutes, seconds = divmod(round(basic["average_duration_min"] * 60), 60)
    with st.grid(4, min_column_width=135):
        st.metric("Total Tracks", basic["total_tracks"])
        st.metric("Identified Artists", artists["artist_id"].nunique())
        st.metric("Music Genres", basic["unique_genres"])
        st.metric("Average Duration", f"{minutes}:{seconds:02d}")

    overview, picks, network, library = st.tabs(
        ["Overview", "You Might Also Like", "New Artists", "All Tracks"],
        key="playlist_view", on_change="rerun",
    )

    # Opening a tab reruns the page, not the Apple Music pipeline.
    if picks.open:
        with picks:
            render_picks(results)
    elif network.open:
        with network:
            render_artist_network(results)
    elif library.open:
        with library:
            render_tracks(tracks)
    else:
        with overview:
            render_overview(tracks, genres, top_artists, diversity, release)

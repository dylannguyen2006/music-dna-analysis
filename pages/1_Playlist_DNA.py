
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st
import plotly.express as px


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_pipeline


# Page configuration
st.set_page_config(
    page_title="Playlist DNA | MusicDNA",
    page_icon="🧬",
    layout="wide")


def is_valid_playlist_url(url):
    try:
        parsed = urlsplit(url)

        return (
            parsed.scheme == "https"
            and parsed.netloc == "music.apple.com"
            and "/playlist/" in parsed.path)

    except ValueError:
        return False


# Page header
st.title("🧬 Playlist DNA")

st.write("Discover the patterns behind your music taste.")

st.caption(
    "Analyze a public Apple Music playlist to explore "
    "genres, artists, diversity, and release trends.")

st.divider()


# Playlist input
with st.form("playlist_form"):
    playlist_url = st.text_input("Apple Music Playlist URL", placeholder="https://music.apple.com/us/playlist/...")
    submitted = st.form_submit_button("Analyze My Music DNA", type="primary")


# Run analysis
if submitted:
    st.session_state.pop("playlist_results", None)
    playlist_url = playlist_url.strip()

    if not is_valid_playlist_url(playlist_url):
        st.error("Please enter a valid public Apple Music playlist URL.")

    else:
        try:
            with st.spinner(
                "Analyzing your playlist. Please wait..."
            ):
                results = run_pipeline(playlist_url)

            st.session_state["playlist_results"] = results
            st.success("Playlist analysis completed!")

        except Exception:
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

    st.divider()
    st.header("Your Music DNA")

    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tracks", basic["total_tracks"])
    col2.metric("Identified Artists", artists["artist_id"].nunique())

    col3.metric("Music Genres", basic["unique_genres"])
    col4.metric("Average Duration", f"{basic['average_duration_min']:.2f} min")
    st.divider()

    # Genre distribution
    st.header("Genre Distribution")

    genre_df = (genres.rename_axis("genre").reset_index())
    col1, col2 = st.columns([2, 1])

    with col1:
        genre_fig = px.pie(genre_df,
            names="genre",
            values="track_count",
            hole=0.55,
            title="Your Music Genres")

        genre_fig.update_traces(textposition="inside", textinfo="percent")

        st.plotly_chart(genre_fig, use_container_width=True)

    with col2:
        st.dataframe(genre_df, hide_index=True, use_container_width=True)

    st.divider()

    # Artist analysis
    st.header("Top Artists")
    artist_df = top_artists.head(10)

    artist_fig = px.bar(
        artist_df,
        x="track_count",
        y="artist_name",
        orientation="h",
        color="track_count",
        color_continuous_scale="Purples",
        labels={"track_count": "Number of Tracks", "artist_name": "Artist"})

    artist_fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)

    st.plotly_chart(
        artist_fig,
        use_container_width=True)

    st.divider()

    # Genre diversity
    st.header("Music Diversity")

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
    st.header("Music Through Time")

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
        title="Release Year Distribution")

    st.plotly_chart(
        release_fig,
        use_container_width=True)

    st.write(
        f"**{release['recent_music_share']:.2f}%** "
        f"of tracks with known release years were released "
        f"in {release['recent_cutoff_year']} or later.")

    st.divider()

    # Playlist explorer
    st.header("Explore Your Playlist")

    display_columns = [
        "track_name",
        "artist_name",
        "genre_group",
        "release_year",
        "duration_min"]

    st.dataframe(
        tracks[display_columns],
        hide_index=True,
        use_container_width=True)

    # Export results
    st.download_button(
        label="Download Playlist Analysis (CSV)",
        data=tracks.to_csv(index=False).encode("utf-8-sig"),
        file_name="musicdna_playlist_analysis.csv",
        mime="text/csv")

    st.caption(
        "This analysis reflects playlist composition, "
        "not actual listening history or listening frequency.")

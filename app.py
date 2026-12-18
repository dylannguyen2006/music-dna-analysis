import streamlit as st

st.set_page_config(
    page_title="MusicDNA",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded")


# Sidebar
with st.sidebar:
    st.title("🎵 MusicDNA")
    st.caption("Music Intelligence Platform")
    st.divider()

    st.markdown("**Version:** 1.0.0")
    st.markdown("**Developer:** Dylan Nguyen")
    st.markdown("**Dataset:** FMA Small")

    st.divider()

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/dylannguyen2006/music-dna-analysis)")


# Hero section
st.caption("MUSIC INTELLIGENCE PLATFORM")

st.title("Discover Your Music DNA.")

st.subheader(
    "Understand your taste. Explore your sound. "
    "Discover new music.")

st.write(
    "MusicDNA is a data science and machine learning "
    "platform designed to explore music preferences, "
    "analyze acoustic characteristics, and discover "
    "similar tracks through audio-based recommendations.")

st.divider()


# Project metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Music Tracks", "8,000")
col2.metric("Audio Features", "518")
col3.metric("Music Genres", "8")
col4.metric("Lift Over Random", "2.48x")

st.caption(
    "Recommendation lift is based on test Precision@10 "
    "using genre matching as a relevance proxy.")
st.divider()

# Feature overview
st.header("Explore MusicDNA")
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("🧬 Playlist DNA")
        st.write(
            "Analyze your playlist's genre distribution, "
            "favorite artists, musical diversity, "
            "and release trends.")

    with st.container(border=True):
        st.subheader("🎧 Music Discovery")
        st.write(
            "Discover acoustically similar tracks "
            "using PCA and cosine similarity.")

with col2:
    with st.container(border=True):
        st.subheader("🎶 Audio DNA")
        st.write(
            "Explore acoustic characteristics and "
            "machine learning-based music clusters.")

    with st.container(border=True):
        st.subheader("📊 Model Insights")
        st.write(
            "Explore model performance, dimensionality "
            "reduction, clustering, and evaluation.")


# Dataset transparency
st.divider()

st.info(
    "Audio analysis and recommendations currently "
    "operate on the FMA Small dataset.")


# Footer
st.caption("Developed by Dylan Nguyen | "
"Data Science & Machine Learning | MusicDNA v1.0.0")

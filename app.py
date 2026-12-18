"""MusicDNA home and navigation."""
from math import pi, sin

import streamlit as st

st.set_page_config(
    page_title="MusicDNA",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


def helix():
    """Decorative illustration for the home page."""
    lines = []
    dots = []
    for i in range(65):
        x = 12 + i * 7
        wave = 77 * sin(i * pi / 20 - 0.3)
        for y, color in [(104 + wave, "#b9a2ff"), (104 - wave, "#6de0d4")]:
            dots.append(f'<circle cx="{x}" cy="{y:.1f}" r="2.8" fill="{color}"/>')
        lines.append(f'<path d="M{x} {104-wave:.1f} V{104+wave:.1f}"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 472 208">'
        '<g stroke="#a78bfa" stroke-width="2.4" stroke-opacity=".43">'
        + "".join(lines) + "</g>" + "".join(dots) + "</svg>"
    )


def home():
    st.html("""
    <style>
    .st-key-intro {
        padding: clamp(1.2rem, 2.5vw, 2.5rem);
        background: radial-gradient(ellipse at 89% 40%, #8b5cf627, transparent 64%);
    }
    </style>
    """)
    with st.container(border=True, key="intro"):
        copy, illustration = st.columns([1.2, 1], vertical_alignment="center", gap="large")
        with copy:
            st.caption("MUSICDNA   /   APPLE MUSIC")
            st.title("Discover your Music\u00a0DNA")
            st.write(
                "See which artists and genres shape your playlist. "
                "Find more songs by those artists, including collaborations you may have missed."
            )
            if st.button("Analyze my playlist", type="primary", icon=":material/arrow_forward:",
                         icon_position="right"):
                st.switch_page(playlist)
        illustration.image(helix(), width="stretch", alt="Two strands of a musical helix")

    st.subheader("Inside Playlist DNA")
    overview, discovery = st.columns(2)
    with overview:
        st.markdown("**Explore your playlist**")
        st.write(
            "Paste a public Apple Music link to see your top artists, genre balance "
            "and release years. Export the track list as a CSV."
        )
    with discovery:
        st.markdown("**You Might Also Like**")
        st.write(
            "Open the recommendations tab for up to ten picks. MusicDNA matches "
            "artist credits and song titles against a local MusicBrainz catalog."
        )
    st.divider()
    with st.expander("Audio model benchmark · FMA Small"):
        st.write(
            "The audio experiment uses PCA and cosine similarity on FMA Small. "
            "The playlist suggestions above use MusicBrainz metadata."
        )
        with st.grid(4, min_column_width=135):
            st.metric("FMA tracks", "8,000")
            st.metric("Audio features", "518")
            st.metric("Genres", "8")
            st.metric("Lift over random", "2.48×")
        st.caption(
            "On 800 test queries, 31.0% of the top ten neighbors shared the query genre, "
            "compared with a 12.5% random baseline. This measures genre agreement."
        )


playlist = st.Page("pages/1_Playlist_DNA.py", title="Playlist DNA", icon=":material/queue_music:")
page = st.navigation([
    st.Page(home, title="Home", icon=":material/home:", default=True),
    playlist,
])
with st.sidebar:
    st.subheader("MusicDNA")
    st.caption("By Dylan Nguyen")
    st.link_button("GitHub repository", "https://github.com/dylannguyen2006/music-dna-analysis")

page.run()

"""Discover artists one shared MusicBrainz recording away from a playlist.

Edges count distinct, normalized song titles. Co-credit is an explanation for
discovery, not a claim about similar audio or a user's listening history.
"""

from collections import Counter, defaultdict, deque
from pathlib import Path
import re

import duckdb

from .match_playlist_artists import (
    CATALOG, STAGES, artist_key, clean_frame, evaluate, read_evidence, title_key,
)
from .playlist_recommendations import VS_CREDIT, version_hint


# Limit the self-join to the credits of known artists first. Large ensemble
# credits make weak links and can otherwise generate thousands of pairs.
SHARED_RECORDINGS = """
WITH seed_credits AS MATERIALIZED (
    SELECT DISTINCT artist AS seed, artist_credit
    FROM artist_credit_name
    WHERE artist IN (SELECT unnest(?))
),
members AS MATERIALIZED (
    SELECT DISTINCT artist_credit, artist
    FROM artist_credit_name
    WHERE artist_credit IN (SELECT artist_credit FROM seed_credits)
),
groups_of_interest AS (
    SELECT artist_credit FROM members
    GROUP BY artist_credit HAVING count(*) BETWEEN 2 AND 6
),
pairs AS MATERIALIZED (
    SELECT s.seed, m.artist AS neighbor, m.artist_credit
    FROM members m JOIN seed_credits s USING (artist_credit)
    JOIN groups_of_interest g USING (artist_credit)
    WHERE m.artist <> s.seed
      AND m.artist NOT IN (SELECT unnest(?))
),
songs AS MATERIALIZED (
    SELECT gid, name, artist_credit FROM recording
    WHERE video IS FALSE AND length >= 30000
      AND artist_credit IN (SELECT artist_credit FROM pairs)
)
SELECT p.seed, a.gid, a.name, r.gid, r.name, c.name
FROM pairs p
JOIN songs r ON r.artist_credit = p.artist_credit
JOIN artist a ON a.id = p.neighbor
JOIN artist_credit c ON c.id = p.artist_credit
"""

GUEST = re.compile(r"(?:\(|\[)(?:feat\.?|featuring|ft\.?)\s+([^)\]]+)(?:\)|\])", re.I)
PLACEHOLDERS = {"various artists", "[unknown]", "[anonymous]", "[no artist]", "[data track]"}


def _resolve(tracks, artists, directory):
    """Use the playlist matcher's name/alias evidence and count unique titles."""
    songs = clean_frame(tracks, ["track_id", "track_name"], "Tracks")
    links = clean_frame(artists, ["track_id", "artist_id", "artist_name"], "Credits")
    if songs.track_id.duplicated().any() or not set(links.track_id).issubset(songs.track_id):
        raise ValueError("Expected unique track IDs and credits belonging to this playlist.")

    titles = dict(zip(songs.track_id, songs.track_name.map(title_key)))
    keys = {artist_key(n) for n in links.artist_name}
    # Some featured artists only appear in Apple titles, outside subtitleLinks.
    for title in songs.track_name:
        for guest in GUEST.findall(title):
            keys.add(artist_key(guest))
            keys.update(artist_key(n) for n in re.split(r",\s*|\s+&\s+", guest) if n.strip())

    evidence = read_evidence(directory, sorted(keys), set(titles.values()), expand=True)
    _, names, hits = evidence
    report, _ = evaluate(links, titles, evidence, len(STAGES) - 1)
    by_mbid = {mbid: i for i, (mbid, _) in names.items()}
    by_artist = defaultdict(set)
    for track, artist in zip(links.track_id, links.artist_id):
        by_artist[artist].add(titles[track])

    seeds = {}
    matches = []
    for row in report.itertuples():
        seed = None
        if row.status == "Supported":
            artist_id = by_mbid[row.suggested_mbid]
            count = len(by_artist[row.apple_artist_id] & hits[artist_id])
            if count:
                seeds[artist_id] = (row.artist, count)
                seed = artist_id
        matches.append((row.artist, row.tracks, row.status, seed))
    # Exclude even name-only and ambiguous candidates from discovery.
    return seeds, set(names), {version_hint(t)[0] for t in titles.values()}, matches


def build_network(tracks, artists, directory=CATALOG):
    """Build the playlist's local graph, indexed by neighbor MBID and seed ID."""
    seeds, excluded, known_titles, matches = _resolve(tracks, artists, directory)
    network = {"seeds": seeds, "neighbors": {}, "matches": matches}
    if not seeds:
        return network
    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        for table in ("artist", "artist_credit_name", "artist_credit", "recording"):
            path = Path(directory) / f"{table}.parquet"
            if not path.is_file():
                raise FileNotFoundError(path)
            db.read_parquet(str(path)).create_view(table)
        cursor = db.execute(SHARED_RECORDINGS, [list(seeds), list(excluded)])
        while batch := cursor.fetchmany(8192):
            for seed, mbid, name, rid, title, credit in batch:
                base, tag = version_hint(title)
                if not base or tag or base in known_titles or VS_CREDIT.search(credit or ""):
                    continue
                if not name or artist_key(name) in PLACEHOLDERS:
                    continue
                neighbor = network["neighbors"].setdefault(mbid, {"name": name, "edges": {}})
                edge = neighbor["edges"].setdefault(seed, {})
                # Keep a deterministic example when a recording has several editions.
                song = (title, rid)
                if base not in edge or song < edge[base]:
                    edge[base] = song
    return network


def _playlist_picks(network, rows, limit):
    """Take one unselected collaborator per playlist artist each round."""
    seeds = network["seeds"]
    groups = defaultdict(list)
    for row in rows:
        for seed, count in row["connections"]:
            groups[seed].append((count, row))
    # Stable sorting preserves the reach ranking for equally frequent partners.
    order = sorted(groups, key=lambda i: (-seeds[i][1], artist_key(seeds[i][0]), i))
    queues = {i: deque(sorted(groups[i], key=lambda pair: -pair[0])) for i in order}
    picks, used = [], set()
    while queues:
        for seed in list(queues):
            queue = queues[seed]
            while queue and queue[0][1]["mbid"] in used:
                queue.popleft()
            if not queue:
                del queues[seed]
                continue
            _, row = queue.popleft()
            used.add(row["mbid"])
            # Align the example, chart and Apple search with the selecting artist.
            edge = network["neighbors"][row["mbid"]]["edges"][seed]
            title, rid = min(edge.values())
            connections = sorted(row["connections"], key=lambda pair: pair[0] != seed)
            picks.append(dict(row, connections=connections, example_title=title, recording_mbid=rid))
            if len(picks) == limit:
                return picks
    return picks


def match_summary(network, rows, min_hits=2, focus=None):
    """Explain selection or lack of evidence for every Apple artist in the playlist."""
    available = Counter(i for node in network["neighbors"].values() for i in node["edges"])
    shown = Counter(i for row in rows for i, _ in row["connections"])
    summary = []
    for name, tracks, status, seed in network["matches"]:
        hits = network["seeds"][seed][1] if seed is not None else 0
        if seed is None:
            reason = {"Review": "Ambiguous artist", "No match": "No name match",
                      "Name only": "No title match"}.get(status, "Unconfirmed")
        elif hits < min_hits:
            reason = "Below title threshold"
        elif not available[seed]:
            reason = "No eligible collaborators"
        elif focus is not None and focus != seed:
            reason = "Other artist selected"
        else:
            reason = "In current picks" if shown[seed] else "Outside current picks"
        summary.append({
            "Playlist artist": name, "Tracks": tracks, "Matched titles": hits,
            "Collaborators": available[seed], "In picks": shown[seed], "Status": reason,
        })
    return summary


def rank_artists(network, *, min_hits=2, focus=None, limit=10, playlist_first=False):
    """Rank by reach, optionally rotating through artists by matched title count."""
    if min_hits < 1 or limit < 1:
        raise ValueError("min_hits and limit must be positive.")
    seeds = network["seeds"]
    rows = []
    for mbid, artist in network["neighbors"].items():
        edges = {i: songs for i, songs in artist["edges"].items()
                 if seeds[i][1] >= min_hits and (focus is None or i == focus)}
        if not edges:
            continue
        ordered = sorted(edges, key=lambda i: (-len(edges[i]), -seeds[i][1], i))
        best = ordered[0]
        title, rid = min(edges[best].values())
        rows.append({
            "mbid": mbid, "artist": artist["name"],
            "connections": [(i, len(edges[i])) for i in ordered],
            "shared_titles": len(set().union(*edges.values())),
            "example_title": title, "recording_mbid": rid,
        })
    rows.sort(key=lambda r: (
        -len(r["connections"]), -r["shared_titles"],
        -max(seeds[i][1] for i, _ in r["connections"]),
        artist_key(r["artist"]), r["mbid"],
    ))
    if playlist_first and focus is None:
        return _playlist_picks(network, rows, limit)
    return rows[:limit]

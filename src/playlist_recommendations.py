"""MusicDNA: explainable same-artist and collaboration recommendations.

Run from the project root:
    python src/playlist_recommendations.py --limit 10 --compare-versions
Uses the existing CSV and MusicBrainz Parquet files. No data is modified.
"""

import argparse
import re
from collections import Counter, defaultdict
from math import isfinite, log1p
from pathlib import Path
from statistics import median

import duckdb
import pandas as pd

if __package__:
    from .match_playlist_artists import CATALOG, PROCESSED, match_playlist_artists, title_key
else:
    from match_playlist_artists import CATALOG, PROCESSED, match_playlist_artists, title_key


# Restrict this scan to credits containing at least one selected artist.
# Keep multiple ISRCs and all matching artists when a recording is shared.
POOL_SQL = """
WITH selected AS (
    SELECT id, gid FROM artist WHERE gid IN (SELECT unnest(?))
),
credits AS (
    SELECT DISTINCT s.gid AS seed, n.artist_credit
    FROM artist_credit_name n JOIN selected s ON n.artist = s.id
),
pool AS MATERIALIZED (
    SELECT r.id, r.gid, r.name, r.length, c.seed, r.artist_credit
    FROM recording r JOIN credits c ON r.artist_credit = c.artist_credit
    WHERE r.video IS FALSE
)
SELECT p.gid, p.name, p.length, p.seed, ac.name, i.isrc
FROM pool p
JOIN artist_credit ac ON ac.id = p.artist_credit
LEFT JOIN isrc i ON i.recording = p.id
"""


def read_pool(directory, mbids):
    pool = {}
    if not mbids:
        return pool
    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        for table in ("artist", "artist_credit_name", "recording", "artist_credit", "isrc"):
            path = Path(directory) / f"{table}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Convert the {table} table first.")
            db.read_parquet(str(path)).create_view(table)
        result = db.execute(POOL_SQL, [list(mbids)])
        while batch := result.fetchmany(16384):
            for gid, name, ms, seed, credit, code in batch:
                if gid not in pool:
                    pool[gid] = dict(title=name, key=title_key(name), duration_ms=ms,
                                     credit=credit, seeds=set(), codes=set())
                pool[gid]["seeds"].add(seed)
                if code and code.strip():
                    pool[gid]["codes"].add(code.strip().upper())
    return pool


def duration_target(tracks):
    """Use the playlist median duration only to break ties among equal artist scores."""
    if "duration_ms" not in tracks:
        return None
    durations = pd.to_numeric(tracks["duration_ms"], errors="coerce").dropna()
    valid = [float(v) for v in durations if isfinite(v) and v > 0]
    return median(valid) if valid else None


# Check only an explicit suffix, preserving titles such as "Live Forever".
# An untagged recording is not guaranteed to be the original studio version.
SUFFIX = re.compile(r"(?:\(([^()]*)\)|\[([^\[\]]*)\]|\s+[-—]\s+([^-—()\[\]]+))$")
# "vs." in a credit can be a collaboration or a mashup. Report it separately.
VS_CREDIT = re.compile(r"(?<=\S)\s+(?:vs\.?|versus)\s+(?=\S)", re.IGNORECASE)
TAGS = (
    ("nightcore", re.compile(r"\bnightcore\b")),
    ("remix", re.compile(r"\b(?:re-?mix|rmx|club mix|extended mix|radio mix)\b")),
    ("mashup", re.compile(r"\bmash[ -]?up\b")),
    ("speed edit", re.compile(r"\b(?:sped[ -]?up|slowed|speed up)\b")),
    ("live/tour", re.compile(
        r"^(?:live|live version|live recording|en vivo)$|^live (?:at|from|in|on)\b"
        r"|\btour (?:19|20)\d\d\b|\bconcert version\b"
    )),
    # Only inspect suffixes here. A remixer's name can precede "radio edit".
    ("radio edit", re.compile(r"(?:^|\s)radio[ -]edit(?: version| mix)?$")),
    ("dubstep edit", re.compile(r"(?:^|\s)dubstep[ -]edit$")),
    ("instrumental", re.compile(r"^(?:inst\.?|instrumental)(?: ver(?:sion)?\.?| mix)?$")),
    ("alternate", re.compile(
        r"^(?:karaoke|acoustic|demo|unplugged|a cappella)(?: version| mix)?$"
    )),
    ("mix", re.compile(r"\bmix$")),
)


def version_hint(title):
    """Return a display grouping key and a tentative suffix label."""
    base = title_key(title)
    labels = []
    while base:
        suffix = SUFFIX.search(base)
        if not suffix:
            break
        text = next(x for x in suffix.groups() if x is not None).strip()
        label = next((name for name, pattern in TAGS if pattern.search(text)), "")
        shorter = title_key(base[:suffix.start()].strip())
        if not label or not shorter:
            break
        # Group explicit original mixes with the base title without demoting them.
        if text != "original mix":
            labels.append(label)
        base = shorter
    return base, " / ".join(dict.fromkeys(labels))


def choose(pool, labels, known, playlist_titles, target_ms, limit, min_hits, versions="any"):
    """Rank candidates, then diversify the display without merging recording IDs."""
    if versions not in ("any", "prefer"):
        raise ValueError("Use versions='any' or versions='prefer'.")
    prefer = versions == "prefer"
    known_families = {
        (seed, version_hint(title)[0]) for seed, keys in known.items() for title in keys
    } if prefer else set()
    evidence = defaultdict(set)
    blocked_codes = set()
    for row in pool.values():
        for seed in row["seeds"]:
            if row["key"] and row["key"] in known[seed]:
                evidence[seed].add(row["key"])
                blocked_codes.update(row["codes"])

    active = {seed: len(keys) for seed, keys in evidence.items() if len(keys) >= min_hits}
    candidates = []
    for gid, row in pool.items():
        if not row["key"] or row["key"] in playlist_titles:
            continue
        if (row["duration_ms"] or 0) < 30_000 or row["codes"] & blocked_codes:
            continue
        seeds = sorted(row["seeds"] & active.keys(), key=lambda s: (-active[s], s))
        if not seeds:
            continue
        # Reward two familiar artists collaborating without favoring very long credits.
        weight = log1p(active[seeds[0]])
        if len(seeds) > 1:
            weight += 0.5 * log1p(active[seeds[1]])
        gap = abs(row["duration_ms"] - target_ms) if target_ms else 0
        candidates.append((-weight, gap, gid, seeds))
    candidates.sort()

    # Use identical base scores for the comparison. Change only how picks are displayed.
    regular, variants = [], []
    for _, _, gid, seeds in candidates:
        base, hint = version_hint(pool[gid]["title"])
        if prefer and any((seed, base) in known_families for seed in seeds):
            continue
        bucket = variants if prefer and hint else regular
        bucket.append((gid, seeds, base, hint))

    selected, seen_titles, seen_codes, families = [], set(), set(), set()
    appearances = Counter()
    # Try unmarked tracks first in prefer mode. Fall back to tagged variants only
    # if the artist cap and duplicate filters leave slots open.
    for bucket, cap in ((regular, 1), (regular, 2), (variants, 1), (variants, 2)):
        for gid, seeds, base, hint in bucket:
            row = pool[gid]
            if row["key"] in seen_titles or row["codes"] & seen_codes:
                continue
            if prefer and any((s, base) in families for s in seeds):
                continue
            if any(appearances[s] >= cap for s in seeds):
                continue
            why = ", ".join(f"{labels[s]} ({active[s]} matched titles)" for s in seeds[:2])
            selected.append({
                "title": row["title"], "artist_credit": row["credit"],
                "duration_ms": row["duration_ms"], "reason": why, "version_hint": hint,
                "recording_mbid": gid, "url": f"https://musicbrainz.org/recording/{gid}",
                "seed_mbids": seeds,
                "credit_review": bool(VS_CREDIT.search(row["credit"] or "")),
            })
            seen_titles.add(row["key"])
            seen_codes.update(row["codes"])
            families.update((s, base) for s in seeds)
            appearances.update(seeds)
            if len(selected) == limit:
                break
        if len(selected) == limit:
            break
    return selected, {
        "seed_artists": len(active), "eligible_recordings": len(candidates),
        "tagged_picks": sum(bool(r["version_hint"]) for r in selected),
        "distinct_picked_seeds": len(appearances),
        "credits_to_review": sum(r["credit_review"] for r in selected),
    }


def compare_picks(previous, current):
    """Separate new recording IDs from new title/artist combinations.

    Title and overlapping seed artist are a proxy, not an identification of a work.
    """
    old_ids = {item["recording_mbid"] for item in previous}
    previous_titles = defaultdict(set)
    for item in previous:
        base, _ = version_hint(item["title"])
        previous_titles[base].update(item["seed_mbids"])
    changes = {}
    for item in current:
        gid = item["recording_mbid"]
        if gid in old_ids:
            changes[gid] = "kept"
            continue
        base, _ = version_hint(item["title"])
        overlap = previous_titles[base].intersection(item["seed_mbids"])
        changes[gid] = "same title" if overlap else "new title"
    return changes


def recommend_playlist(tracks, artists, *, directory=CATALOG, limit=10, min_hits=2,
                       versions="any", compare=False):
    """Accept the tracks and artists DataFrames returned by the Apple Music pipeline."""
    if limit < 1 or min_hits < 1:
        raise ValueError("Both limit and min_hits must be positive.")
    matches, coverage = match_playlist_artists(tracks, artists, directory, include_aliases=True)
    supported = matches[matches.status.eq("Supported")]
    possible = supported[supported.best_title_hits.ge(min_hits)]
    labels = dict(zip(possible.suggested_mbid, possible.artist))
    apple_to_mb = dict(zip(possible.apple_artist_id, possible.suggested_mbid))
    titles = {str(i).strip(): title_key(t) for i, t in zip(tracks.track_id, tracks.track_name)}
    known = defaultdict(set)
    for apple_id, track_id in zip(artists.artist_id, artists.track_id):
        mbid = apple_to_mb.get(str(apple_id).strip())
        if mbid:
            known[mbid].add(titles[str(track_id).strip()])

    pool = read_pool(directory, labels)
    inputs = (pool, labels, known, set(titles.values()), duration_target(tracks), limit, min_hits)
    selected, stats = choose(*inputs, versions="prefer" if compare else versions)
    stats.update(coverage, supported_artists=len(supported))
    if compare:
        baseline, old = choose(*inputs, versions="any")
        changes = compare_picks(baseline, selected)
        stats["comparison"] = {
            "previous": baseline,
            "previous_tagged": old["tagged_picks"],
            "previous_seeds": old["distinct_picked_seeds"],
            "retained": list(changes.values()).count("kept"),
            "changes": changes,
            "previous_credits_to_review": old["credits_to_review"],
        }
    return selected, stats


def main():
    parser = argparse.ArgumentParser(description="Suggest recordings from familiar playlist artists.")
    parser.add_argument("--tracks", type=Path, default=PROCESSED / "personal_playlist_features.csv")
    parser.add_argument("--credits", type=Path, default=PROCESSED / "track_artists.csv")
    parser.add_argument("--directory", type=Path, default=CATALOG)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--min-hits", type=int, default=2, help="Minimum distinct matching titles per seed")
    parser.add_argument("--links", action="store_true", help="Include MusicBrainz recording pages")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--versions", choices=("any", "prefer"), default="any",
                      help="Keep the previous ranking or prefer titles without version tags")
    mode.add_argument("--compare-versions", action="store_true",
                      help="Compare any vs prefer using one catalog scan for both lists")
    args = parser.parse_args()
    try:
        tracks, artists = [
            pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            for p in (args.tracks, args.credits)
        ]
        print("Matching artists and checking local recordings...", flush=True)
        items, stats = recommend_playlist(
            tracks, artists, directory=args.directory, limit=args.limit, min_hits=args.min_hits,
            versions=args.versions, compare=args.compare_versions,
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))

    print(f"Tracks with title evidence: {stats['tracks_with_title_support']}/{stats['playlist_tracks']}")
    print(f"Supported artists: {stats['supported_artists']}")
    print(f"Seed artists (at least {args.min_hits} distinct titles): {stats['seed_artists']}")
    print(f"Eligible recordings before display filters: {stats['eligible_recordings']:,}")
    changes = {}
    if args.compare_versions:
        cmp = stats["comparison"]
        changes = cmp["changes"]
        counts = Counter(changes.values())
        print("\n--- Version comparison ---")
        print(f"Title tags detected: {cmp['previous_tagged']}/{len(cmp['previous'])} -> {stats['tagged_picks']}/{len(items)}")
        print(f"Credits to review (vs.): {cmp['previous_credits_to_review']} -> {stats['credits_to_review']}")
        print(f"Distinct seed artists in picks: {cmp['previous_seeds']} -> {stats['distinct_picked_seeds']}")
        print(f"Recordings kept: {cmp['retained']} | New picks: {len(items) - cmp['retained']}")
        print(f"Of new picks: {counts['new title']} new title/artist combinations, "
              f"{counts['same title']} same base title and shared seed")
        print("Previous picks flagged by title:")
        for i, old in enumerate(cmp["previous"], 1):
            if old["version_hint"]:
                print(f"  {i}. {old['title']} | {old['version_hint']}")
    policy = "prefer" if args.compare_versions else args.versions
    print(f"\n--- MusicDNA picks ({len(items)}/{args.limit}, versions={policy}) ---")
    for rank, item in enumerate(items, 1):
        minutes, seconds = divmod(item["duration_ms"] // 1000, 60)
        change = changes.get(item["recording_mbid"])
        fresh = {"new title": "[NEW] ", "same title": "[SAME TITLE] "}.get(change, "")
        print(f"{rank:>2}. {fresh}{item['title']} | {item['artist_credit']} | {minutes}:{seconds:02d}")
        print(f"    Based on: {item['reason']}")
        if item["version_hint"]:
            print(f"    Title tag: {item['version_hint']}")
        if item["credit_review"]:
            print("    Review: vs. in artist credit (version uncertain)")
        if args.links:
            print(f"    {item['url']}")
    if len(items) < args.limit:
        print("Fewer eligible picks than requested. The artist and repetition limits were kept.")
        if args.min_hits > 1:
            print("For a broader, less restrictive comparison, try --min-hits 1.")


if __name__ == "__main__":
    main()

import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import pandas as pd

if __package__:
    from .musicbrainz_catalog import CATALOG
    from .recording_quality import normalize
else:
    from musicbrainz_catalog import CATALOG
    from recording_quality import normalize


PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
# Apple Music sometimes places a featured artist in the title. Keep version labels.
FEATURE = re.compile(r"\s*(?:\((?:feat\.?|featuring)\s+[^()]+\)|\[(?:feat\.?|featuring)\s+[^\[\]]+\])$")


def title_key(title):
    return FEATURE.sub("", normalize(title)).strip()


def artist_key(name):
    # Use the same name comparison as musicbrainz_catalog.lookup().
    return unicodedata.normalize("NFC", name.strip()).lower()


def clean_frame(df, columns, label):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{label} is empty.")
    out = df[columns].copy()
    for column in columns:
        out[column] = out[column].astype("string").str.strip()
        if out[column].isna().any() or out[column].eq("").any():
            raise ValueError(f"{label}: empty {column}.")
    return out


STAGES = ("Primary", "+Aliases", "+Credits")
SOURCES = ("primary", "alias", "credit")


def read_evidence(directory, keys, playlist_titles, expand):
    """Find exact name candidates and keep only titles relevant to this playlist."""
    tables = ["artist", "artist_credit_name", "recording"]
    if expand:
        tables.append("artist_alias")
    # index[name][artist_id] records the first source that produced this identity.
    index = defaultdict(dict)
    names = {}
    hits = defaultdict(set)
    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        for table in tables:
            path = Path(directory) / f"{table}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run python src/musicbrainz_to_parquet.py {table}")
            db.read_parquet(str(path)).create_view(table)

        main = db.execute("""
            SELECT id, gid, name, lower(nfc_normalize(name)) AS name_key
            FROM artist WHERE lower(nfc_normalize(name)) IN (SELECT unnest(?))
        """, [keys]).fetchall()
        for artist_id, mbid, name, key in main:
            index[key][artist_id] = 0
            names[artist_id] = (mbid, name)

        if expand:
            for level, table in enumerate(("artist_alias", "artist_credit_name"), 1):
                # Both table names are fixed above. Playlist text is bound as a parameter.
                rows = db.execute(f"""
                    SELECT DISTINCT artist, lower(nfc_normalize(name)) AS name_key
                    FROM {table}
                    WHERE lower(nfc_normalize(name)) IN (SELECT unnest(?))
                """, [keys]).fetchall()
                for artist_id, key in rows:
                    index[key].setdefault(artist_id, level)
            extra = {i for group in index.values() for i in group} - names.keys()
            if extra:
                for i, gid, name in db.execute("""
                    SELECT id, gid, name FROM artist WHERE id IN (SELECT unnest(?))
                """, [list(extra)]).fetchall():
                    names[i] = (gid, name)
                if extra - names.keys():
                    raise ValueError("Unknown artist IDs. Check that all Parquet files use one snapshot.")

        if names:
            result = db.execute("""
                WITH credits AS (
                    SELECT DISTINCT artist, artist_credit FROM artist_credit_name
                    WHERE artist IN (SELECT unnest(?))
                )
                SELECT c.artist, r.name FROM credits c
                JOIN recording r ON r.artist_credit = c.artist_credit
                WHERE r.video IS FALSE
            """, [list(names)])
            while batch := result.fetchmany(16384):
                for artist_id, title in batch:
                    key = title_key(title)
                    if key and key in playlist_titles:
                        hits[artist_id].add(key)
    return index, names, hits


def evaluate(links, title_by_id, evidence, level):
    """Require exactly one title-supported candidate and flag conflicting Apple IDs."""
    index, names, hits = evidence
    results = []
    for apple_id, group in links.groupby("artist_id", sort=False):
        ids = set(group.track_id)
        sources = {}
        for apple_name in group.artist_name.unique():
            for artist_id, source in index.get(artist_key(apple_name), {}).items():
                if source <= level:
                    sources[artist_id] = min(source, sources.get(artist_id, source))
        candidates = {
            i: {t for t in ids if title_by_id[t] in hits[i]} for i in sources
        }
        supported = [i for i, matched in candidates.items() if matched]
        mbid = canonical = source_name = ""
        matched_ids = set()
        if len(supported) == 1:
            winner = supported[0]
            status = "Supported"
            mbid, canonical = names[winner]
            source_name = SOURCES[sources[winner]]
            matched_ids = candidates[winner]
        elif len(candidates) > 1:
            status = "Review"
        elif candidates:
            status = "Name only"
        else:
            status = "No match"
        results.append({
            "apple_artist_id": apple_id, "artist": group.artist_name.iloc[0], "tracks": len(ids),
            "candidates": len(candidates), "status": status,
            "suggested_mbid": mbid, "matched_ids": matched_ids,
            "best_title_hits": max(map(len, candidates.values()), default=0),
            "mb_name": canonical, "source": source_name,
        })

    usage = Counter(r["suggested_mbid"] for r in results if r["suggested_mbid"])
    supported_tracks = set()
    for row in results:
        matched_ids = row.pop("matched_ids")
        if usage[row["suggested_mbid"]] > 1:
            row.update(status="Review", suggested_mbid="", source="", mb_name="")
        elif row["status"] == "Supported":
            supported_tracks.update(matched_ids)
    report = pd.DataFrame(results).sort_values(
        ["tracks", "artist"], ascending=[False, True], ignore_index=True
    )
    return report, supported_tracks


def run_stages(tracks, artists, directory=CATALOG, expand=False):
    songs = clean_frame(tracks, ["track_id", "track_name"], "Tracks")
    links = clean_frame(artists, ["track_id", "artist_id", "artist_name"], "Credits")
    if songs.track_id.duplicated().any():
        raise ValueError("Duplicate Apple track IDs in the playlist.")
    if not set(links.track_id).issubset(songs.track_id):
        raise ValueError("Credits include tracks outside the playlist. Check both CSV files.")
    links = links.drop_duplicates()
    title_by_id = dict(zip(songs.track_id, songs.track_name.map(title_key)))
    keys = sorted({artist_key(s) for s in links.artist_name})
    evidence = read_evidence(directory, keys, set(title_by_id.values()), expand)
    stages = STAGES if expand else STAGES[:1]
    return {
        stage: evaluate(links, title_by_id, evidence, level)
        for level, stage in enumerate(stages)
    }


def match_playlist_artists(tracks, artists, directory=CATALOG, *, include_aliases=False):
    """Preserve primary-only matching by default. Opt in to aliases and credited names."""
    stages = run_stages(tracks, artists, directory, expand=include_aliases)
    report, matched = stages[STAGES[-1] if include_aliases else STAGES[0]]
    return report, {
        "playlist_tracks": len(tracks),
        "tracks_with_artist_credits": artists.track_id.astype(str).str.strip().nunique(),
        "tracks_with_title_support": len(matched),
    }


def print_comparison(stages, total, inspect):
    original, base_tracks = stages[STAGES[0]]
    print("\n--- Artist matching comparison ---")
    print(f"Apple artists: {len(original)} | Playlist tracks: {total}")
    print("Stage      Supported  Name only  Review  No match   Tracks   Coverage")
    for label, (report, covered) in stages.items():
        c = Counter(report.status)
        print(f"{label:<10} {c['Supported']:>9} {c['Name only']:>10} {c['Review']:>7}"
              f" {c['No match']:>9} {len(covered):>8} {len(covered)/total:>9.1%}")
    updated, new_tracks = stages[STAGES[-1]]
    print(f"Tracks gained: {len(new_tracks - base_tracks)} | Tracks lost: {len(base_tracks - new_tracks)}")
    updated = updated.copy()
    updated["before"] = updated.apple_artist_id.map(original.set_index("apple_artist_id").status)
    changed = updated[updated.status != updated.before]
    print(f"Artists with changed status: {len(changed)}")
    show = ["artist", "before", "status", "candidates", "best_title_hits", "source", "mb_name"]
    if len(changed):
        print(changed[show].head(12).to_string(index=False))
    if inspect:
        want = {artist_key(s) for s in inspect}
        subset = updated[updated.artist.map(artist_key).isin(want)]
        print("\n--- Selected artists ---")
        print(subset[show].to_string(index=False) if len(subset) else "No requested name in the Apple credits.")
    print("Stages are cumulative. Coverage counts playlist tracks with artist and title evidence.")


def main():
    parser = argparse.ArgumentParser(description="Check playlist artists against local MusicBrainz.")
    parser.add_argument("--tracks", type=Path, default=PROCESSED / "personal_playlist_features.csv")
    parser.add_argument("--credits", type=Path, default=PROCESSED / "track_artists.csv")
    parser.add_argument("--directory", type=Path, default=CATALOG)
    parser.add_argument("--compare", action="store_true", help="Compare primary names, aliases and credits")
    parser.add_argument("--inspect", nargs="+", help="Show chosen Apple artists in comparison mode")
    args = parser.parse_args()
    try:
        tracks, artists = [
            pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            for p in (args.tracks, args.credits)
        ]
        print("Checking local MusicBrainz recordings...", flush=True)
        if args.compare or args.inspect:
            stages = run_stages(tracks, artists, args.directory, expand=True)
            print_comparison(stages, len(tracks), args.inspect)
            return
        report, coverage = match_playlist_artists(tracks, artists, args.directory)
    except (ValueError, OSError, duckdb.Error) as exc:
        parser.error(str(exc))

    print("\n--- Apple Music artist matching ---")
    print(f"Distinct Apple artist IDs: {len(report)}")
    for status in ("Supported", "Name only", "Review", "No match"):
        count = int(report.status.eq(status).sum())
        print(f"{status}: {count} ({count / len(report):.1%})")
    total = coverage["playlist_tracks"]
    hits = coverage["tracks_with_title_support"]
    print(f"Tracks with artist credits: {coverage['tracks_with_artist_credits']}/{total}")
    print(f"Tracks with artist and title evidence: {hits}/{total} ({hits / total:.1%})")
    print("\n--- Most credited artists ---")
    print(report[["artist", "tracks", "candidates", "best_title_hits", "status"]].head(10).to_string(index=False))
    print("Supported means one artist candidate has matching titles. Recording IDs remain separate.")


if __name__ == "__main__":
    main()
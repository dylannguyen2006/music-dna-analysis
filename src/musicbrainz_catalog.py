import argparse
import unicodedata
from pathlib import Path

import duckdb

CATALOG = Path("/mnt/d/MusicDNA/processed/musicbrainz")
TABLES = ("artist", "artist_credit_name", "artist_credit", "recording")

# Keep one relationship per artist and credit, even if multiple positions
# point to the same artist. Different recordings may have identical titles.
RECORDINGS = """
WITH credits AS (
    SELECT DISTINCT artist, artist_credit
    FROM artist_credit_name
    WHERE artist IN (SELECT unnest(?))
),
matches AS (
    SELECT c.artist, r.id, r.gid, r.name, r.length, r.artist_credit
    FROM credits c
    JOIN recording r ON r.artist_credit = c.artist_credit
    WHERE r.video IS FALSE
),
ranked AS (
    SELECT *, count(*) OVER (PARTITION BY artist) AS total,
           row_number() OVER (
               PARTITION BY artist ORDER BY lower(name), id
           ) AS sample_number
    FROM matches
)
SELECT r.artist, r.total, r.gid, r.name, r.length, ac.name
FROM ranked r
LEFT JOIN artist_credit ac ON ac.id = r.artist_credit
WHERE r.sample_number <= ?
ORDER BY r.artist, r.sample_number
"""


def lookup(terms, *, by_mbid=False, limit=3, directory=CATALOG):
    """Resolve exact names or MBIDs, keeping each matched artist separate.

    Return a list of artist profiles and a list of unmatched search terms.
    Counts cover non-video recordings on which the artist is credited.
    The sample is alphabetical and is not a ranking of recommendations.
    """
    if limit < 1:
        raise ValueError("Use a positive sample limit.")
    if isinstance(terms, str):
        terms = [terms]
    requested = {
        unicodedata.normalize("NFC", s.strip()).lower(): s for s in terms if s.strip()
    }
    if not requested:
        raise ValueError("Supply at least one artist name or MBID.")

    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        for table in TABLES:
            path = Path(directory) / f"{table}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Convert the {table} table first.")
            db.read_parquet(str(path)).create_view(table)

        # Only the field expression is selected here. All user input is bound.
        key = "gid" if by_mbid else "lower(nfc_normalize(name))"
        artists = db.execute(
            f"""SELECT id, gid, name, {key} AS match_key
                FROM artist WHERE {key} IN (SELECT unnest(?))
                ORDER BY name, id""",
            [list(requested)],
        ).fetchall()

        profiles = {}
        for artist_id, mbid, name, matched in artists:
            requested.pop(matched, None)
            profiles[artist_id] = {
                "artist_id": artist_id, "artist_mbid": mbid, "name": name,
                "recording_count": 0, "sample": [],
            }

        if profiles:
            rows = db.execute(RECORDINGS, [list(profiles), limit]).fetchall()
            for artist_id, total, mbid, title, duration, credit in rows:
                profile = profiles[artist_id]
                profile["recording_count"] = total
                profile["sample"].append({
                    "recording_mbid": mbid, "title": title,
                    "duration_ms": duration, "credit": credit,
                })

    return list(profiles.values()), list(requested.values())


def main():
    parser = argparse.ArgumentParser(description="Inspect credited MusicBrainz recordings.")
    search = parser.add_mutually_exclusive_group(required=True)
    search.add_argument("--artists", nargs="+", help="Exact artist names, ignoring case")
    search.add_argument("--mbids", nargs="+", help="Artist MusicBrainz identifiers")
    parser.add_argument("--limit", type=int, default=3, help="Examples per artist")
    parser.add_argument("--directory", type=Path, default=CATALOG)
    args = parser.parse_args()
    try:
        profiles, missing = lookup(
            args.artists or args.mbids, by_mbid=bool(args.mbids),
            limit=args.limit, directory=args.directory,
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))

    print(f"Matched artist identities: {len(profiles)}")
    for p in profiles:
        print(f"\n{p['name']} | {p['recording_count']:,} non-video recordings")
        print(f"Artist MBID: {p['artist_mbid']}")
        for track in p["sample"]:
            ms = track["duration_ms"]
            duration = "?" if ms is None else f"{ms // 60000}:{ms // 1000 % 60:02}"
            print(f"  {track['title']} | {track['credit']} | {duration}")
    if missing:
        print("\nUnmatched:", ", ".join(missing))


if __name__ == "__main__":
    main()

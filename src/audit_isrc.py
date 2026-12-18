import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

if __package__:
    from .musicbrainz_catalog import CATALOG, lookup
    from .recording_quality import normalize
else:
    from musicbrainz_catalog import CATALOG, lookup
    from recording_quality import normalize


def load_codes(directory, mbids):
    """Resolve internal recording IDs before joining the snapshot's ISRC table."""
    directory = Path(directory)
    codes = {mbid: set() for mbid in mbids}
    if not codes:
        return codes
    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        rows = db.execute(
            """
            WITH selected AS (
                SELECT id, gid FROM read_parquet(?)
                WHERE gid IN (SELECT unnest(?))
            )
            SELECT r.gid, i.isrc
            FROM selected r JOIN read_parquet(?) i ON i.recording = r.id
            """,
            [str(directory / "recording.parquet"), list(codes), str(directory / "isrc.parquet")],
        ).fetchall()
    for mbid, code in rows:
        if code and code.strip():
            codes[mbid].add(code.strip().upper())
    return codes


def candidate_pairs(records, max_gap):
    groups = defaultdict(list)

    for mbid, r in records.items():
        duration = r["duration_ms"]
        key = (
            normalize(r["title"]),
            normalize(r["credit"])
        )

        if duration and duration > 0 and all(key):
            groups[key].append((duration, mbid))

    for group in groups.values():
        group.sort()

        for i, (duration, left) in enumerate(group):
            for j in range(i + 1, len(group)):
                other_duration, right = group[j]
                gap = other_duration - duration

                if gap > max_gap:
                    break

                yield left, right, gap


def compare_codes(left, right):
    if not left or not right:
        return "Missing"
    return "Disjoint" if left.isdisjoint(right) else "Shared"


def report(records, codes, thresholds, show):
    thresholds = sorted(set(thresholds))
    counts = {t: Counter() for t in thresholds}
    near = {t: set() for t in thresholds}
    examples = defaultdict(list)
    requested = {normalize(title): title for title in show}
    for left, right, gap in candidate_pairs(records, thresholds[-1]):
        state = compare_codes(codes[left], codes[right])
        for t in thresholds:
            if gap <= t:
                counts[t][state] += 1
                near[t].update((left, right))
        title = normalize(records[left]["title"])
        if title in requested and len(examples[title]) < 3:
            examples[title].append((gap, state, left, right))

    print(f"Distinct recording MBIDs: {len(records):,}")
    print(f"Recordings with ISRC: {sum(bool(s) for s in codes.values()):,}")
    print("\nMax gap   Near MBIDs    Pairs    Shared   Disjoint   Missing")
    for t in thresholds:
        c = counts[t]
        print(f"{t:>5} ms {len(near[t]):>11,} {sum(c.values()):>8,}"
              f" {c['Shared']:>9,} {c['Disjoint']:>10,} {c['Missing']:>9,}")
    print("Each row is cumulative. No recordings changed.")
    for title, label in requested.items():
        print(f"\n{label} | up to three example pairs")
        if not examples[title]:
            print("  No matching pair within the largest gap.")
        for gap, state, left, right in examples[title]:
            print(f"  {records[left]['credit']} | {gap} ms | {state}")
            for mbid in (left, right):
                print(f"    {mbid} | {', '.join(sorted(codes[mbid])) or 'no ISRC'}")


def main():
    parser = argparse.ArgumentParser(description="Compare ISRCs of similar recordings.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--artists", nargs="+")
    group.add_argument("--mbids", nargs="+", help="Artist MBIDs")
    parser.add_argument("--directory", type=Path, default=CATALOG)
    parser.add_argument("--gaps-ms", nargs="+", type=int, default=[0, 500, 1000, 2000])
    parser.add_argument("--show", nargs="+", default=[], help="Inspect pairs by track title")
    args = parser.parse_args()
    if min(args.gaps_ms) < 0:
        parser.error("Time gaps must be nonnegative.")
    if not (args.directory / "isrc.parquet").is_file():
        parser.error("Missing isrc.parquet. Convert the isrc table first.")
    try:
        profiles, missing = lookup(
            args.artists or args.mbids, by_mbid=bool(args.mbids),
            directory=args.directory, limit=sys.maxsize,
        )
        if missing:
            parser.error("Unmatched artists: " + ", ".join(missing))
        print(f"Matched artist identities: {len(profiles)}", flush=True)
        records = {}
        for p in profiles:
            if p["recording_count"] != len(p["sample"]):
                parser.error(f"Incomplete recording list for {p['name']}")
            for r in p["sample"]:
                records[r["recording_mbid"]] = r
        codes = load_codes(args.directory, records)
        report(records, codes, args.gaps_ms, args.show)
    except (duckdb.Error, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
import argparse
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import duckdb
if __package__:
    from .musicbrainz_catalog import CATALOG, lookup
else:
    from musicbrainz_catalog import CATALOG, lookup


PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-", "–": "-"})


def normalize(text):
    """Keep accents, punctuation with meaning, and version labels such as JP ver."""
    cleaned = unicodedata.normalize("NFC", text or "").translate(PUNCTUATION)
    return " ".join(cleaned.casefold().split())


def audit_recordings(records, short_ms=30_000, tolerance_ms=2_000):
    """Flag rows for review. A match is evidence to inspect, not proof of identity."""
    if short_ms < 0 or tolerance_ms < 0:
        raise ValueError("Thresholds must be nonnegative.")

    # A collaboration can appear in several artist profiles.
    unique = {r["recording_mbid"]: r for r in records}
    short, missing = [], []
    groups = defaultdict(list)
    for record in unique.values():
        duration = record["duration_ms"]
        if duration is None or duration <= 0:
            missing.append(record)
            continue
        if duration < short_ms:
            short.append(record)
        title = normalize(record["title"])
        credit = normalize(record["credit"])
        if title and credit:
            groups[title, credit].append(record)

    # In duration order, a track's closest other duration must be a neighbor.
    # Count each flagged MBID once, even if several comparisons match.
    near = set()
    examples = []
    for group in groups.values():
        group.sort(key=lambda r: (r["duration_ms"], r["recording_mbid"]))
        for left, right in zip(group, group[1:]):
            if right["duration_ms"] - left["duration_ms"] <= tolerance_ms:
                near.update((left["recording_mbid"], right["recording_mbid"]))
                examples.append((left, right))

    return {
        "total": len(unique), "short": short, "missing": missing,
        "near_ids": near, "neighbor_examples": examples,
    }


def print_counts(label, audit):
    print(f"{label:<26} {audit['total']:>7,} {len(audit['short']):>7,}"
          f" {len(audit['missing']):>9,} {len(audit['near_ids']):>7,}")


def example_line(record):
    seconds = record["duration_ms"] / 1000
    return (f"{record['title']} | {record['credit']} | {seconds:.3f}s"
            f" | {record['recording_mbid']}")


def main():
    parser = argparse.ArgumentParser(description="Audit non-video MusicBrainz recordings.")
    search = parser.add_mutually_exclusive_group(required=True)
    search.add_argument("--artists", nargs="+", help="Exact names, ignoring case")
    search.add_argument("--mbids", nargs="+", help="Artist MusicBrainz identifiers")
    parser.add_argument("--directory", type=Path, default=CATALOG)
    parser.add_argument("--short-seconds", type=int, default=30)
    parser.add_argument("--tolerance-ms", type=int, default=2000)
    parser.add_argument("--examples", type=int, default=1, help="Examples per flag per artist")
    args = parser.parse_args()
    if min(args.short_seconds, args.tolerance_ms, args.examples) < 0:
        parser.error("Thresholds and example counts must be nonnegative.")

    # Request all non-video recordings for just the selected artists.
    try:
        profiles, missing = lookup(
            args.artists or args.mbids, by_mbid=bool(args.mbids),
            directory=args.directory, limit=sys.maxsize,
        )
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))
    if missing:
        print("Unmatched artists:", ", ".join(missing))
    if not profiles:
        parser.error("No matching artists.")

    print(f"Short < {args.short_seconds}s | Near = same normalized title and credit,"
          f" gap <= {args.tolerance_ms}ms")
    print(f"{'Artist':<26} {'Total':>7} {'Short':>7} {'No time':>9} {'Near':>7}")
    reports = []
    for p in profiles:
        if len(p["sample"]) != p["recording_count"]:
            parser.error(f"Incomplete recording list for {p['name']}.")
        report = audit_recordings(p["sample"], args.short_seconds * 1000, args.tolerance_ms)
        reports.append((p, report))
        print_counts(f"{p['name']} [{p['artist_id']}]", report)

    combined = audit_recordings(
        (r for p in profiles for r in p["sample"]),
        args.short_seconds * 1000, args.tolerance_ms,
    )
    print_counts("Distinct recording MBIDs", combined)
    print("Artist-recording credits:", sum(p["recording_count"] for p in profiles))
    print("Short and Near can overlap. No recordings removed.")

    for p, report in reports:
        for row in report["short"][:args.examples]:
            print(f"\nSHORT | {p['name']}\n  {example_line(row)}")
        for left, right in report["neighbor_examples"][:args.examples]:
            print(f"\nREVIEW | {p['name']}\n  {example_line(left)}\n  {example_line(right)}")


if __name__ == "__main__":
    main()
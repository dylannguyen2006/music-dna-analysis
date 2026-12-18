import argparse
import re
import tempfile
import unicodedata
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

if __package__:
    from .musicbrainz_schema import SELECTED_TABLES, get_table_schema, load_schema
else:
    from musicbrainz_schema import SELECTED_TABLES, get_table_schema, load_schema


TYPES = {
    "SERIAL": pa.int32(), "INTEGER": pa.int32(), "SMALLINT": pa.int16(),
    "BOOLEAN": pa.bool_(), "TIMESTAMP": pa.timestamp("us", tz="UTC"),
    "TEXT": pa.string(), "VARCHAR": pa.string(), "CHAR": pa.string(),
    "UUID": pa.string(),
}
# Escapes emitted by PostgreSQL COPY TO in text format. Match each pair once.
ESCAPES = {"\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
ESCAPE_PAIR = re.compile(r"\\(.)", re.DOTALL)


def unescape_column(values):
    """Decode only strings containing backslashes. Preserve empty strings and NULL."""
    mask = pc.fill_null(pc.match_substring(values, pattern="\\"), False)
    if not pc.any(mask).as_py():
        return values

    def decode(match):
        code = match[1]
        if code not in ESCAPES:
            raise ValueError(f"Unexpected COPY escape {match[0]!r}")
        return ESCAPES[code]

    changed = [ESCAPE_PAIR.sub(decode, x) for x in pc.filter(values, mask).to_pylist()]
    return pc.replace_with_mask(values, mask, pa.array(changed, type=values.type))


def write_parquet(source, target, columns, block_size=8 * 1024**2):
    """Stream the headerless dump, enforcing the ordered SQL column types."""
    types = {}
    for col in columns:
        type_name = col["definition"].split()[0].split("(")[0].upper()
        if type_name not in TYPES:
            raise ValueError(f"Unsupported type {type_name} in {col['name']}")
        types[col["name"]] = TYPES[type_name]

    reader = csv.open_csv(
        source,
        read_options=csv.ReadOptions(column_names=list(types), block_size=block_size),
        parse_options=csv.ParseOptions(
            delimiter="\t", quote_char=False, escape_char=False, ignore_empty_lines=False
        ),
        convert_options=csv.ConvertOptions(
            column_types=types, null_values=[r"\N"], strings_can_be_null=True,
            true_values=["t", "true"], false_values=["f", "false"],
        ),
    )
    rows = 0
    with reader, pq.ParquetWriter(target, reader.schema, compression="zstd") as writer:
        for batch in reader:
            arrays = [
                unescape_column(c) if pa.types.is_string(c.type) else c
                for c in batch.columns
            ]
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=batch.schema))
            rows += batch.num_rows
            if rows // 1_000_000 != (rows - batch.num_rows) // 1_000_000:
                print(f"Written {rows:,} rows...", flush=True)
    if not rows:
        raise ValueError(f"No rows found in {source}")
    return rows


def verify(path, table, columns, expected_rows, names):
    """Check the saved file. Artist names are for inspection, never identity keys."""
    if pq.read_schema(path).names != [c["name"] for c in columns]:
        raise ValueError("Unexpected Parquet column names or order.")
    with duckdb.connect(":memory:", config={"threads": 4, "memory_limit": "2GB"}) as db:
        artist = table == "artist"
        metrics = "count(*)"
        if artist:
            metrics += ", count(DISTINCT id), count(DISTINCT gid)"
        rows, *unique = db.execute(
            f"SELECT {metrics} FROM read_parquet(?)", [str(path)]
        ).fetchone()
        if rows != expected_rows or rows == 0:
            raise ValueError(f"Expected {expected_rows:,} rows, found {rows:,}.")
        print(f"Parquet rows: {rows:,} | Columns: {len(columns)}")
        if artist:
            print(f"Unique artist IDs: {unique[0]:,} | Unique MBIDs: {unique[1]:,}")
            if unique != [rows, rows]:
                raise ValueError("Duplicate or missing artist IDs or MBIDs.")
        if names:
            terms = [unicodedata.normalize("NFC", name).lower() for name in names]
            placeholders = ", ".join("?" for _ in terms)
            matches = db.execute(
                f"""SELECT id, name, gid FROM read_parquet(?)
                    WHERE lower(nfc_normalize(name)) IN ({placeholders})
                    ORDER BY name, id""",
                [str(path), *terms],
            ).fetchall()
            print(f"Artist name matches: {len(matches)}")
            for artist_id, name, gid in matches:
                print(f"  {artist_id} | {name} | {gid}")


def main():
    parser = argparse.ArgumentParser(description="Convert a MusicBrainz table to Parquet.")
    parser.add_argument("table", choices=SELECTED_TABLES)
    parser.add_argument("--root", type=Path, default=Path("/mnt/d/MusicDNA"))
    parser.add_argument("--expected-rows", type=int, help="Independent raw row count")
    parser.add_argument("--find", nargs="+", help="Look up exact artist names after conversion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replace", action="store_true", help="Replace a verified output on success")
    mode.add_argument("--check-only", action="store_true", help="Query an existing Parquet file")
    args = parser.parse_args()
    if args.find and args.table != "artist":
        parser.error("--find applies only to the artist table")
    if args.expected_rows is not None and args.expected_rows <= 0:
        parser.error("--expected-rows must be positive")

    raw = args.root / "raw" / "musicbrainz"
    source = raw / "extracted" / "mbdump" / args.table
    output = args.root / "processed" / "musicbrainz" / f"{args.table}.parquet"
    sql = load_schema(raw / "schema" / "CreateTables.sql")
    columns = get_table_schema(sql, args.table)
    if args.check_only:
        expected = args.expected_rows or pq.read_metadata(output).num_rows
        verify(output, args.table, columns, expected, args.find)
        return
    if output.exists() and not args.replace:
        parser.error(f"{output} already exists. Use --check-only or --replace.")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Converting {source} ...", flush=True)
    # Place the temporary file on the same drive. Never publish partial output.
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        pending = Path(folder) / output.name
        rows = write_parquet(source, pending, columns)
        print(f"Source rows: {rows:,}")
        if args.expected_rows is not None and rows != args.expected_rows:
            raise ValueError(f"Expected {args.expected_rows:,} source rows, got {rows:,}.")
        verify(pending, args.table, columns, rows, args.find)
        pending.replace(output)
    print(f"Saved: {output} ({output.stat().st_size / 1024**2:.2f} MiB)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, duckdb.Error, pa.ArrowException) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
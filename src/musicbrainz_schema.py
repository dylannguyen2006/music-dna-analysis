import argparse
import re
from itertools import islice
from pathlib import Path

ROOT = Path("/mnt/d/MusicDNA/raw/musicbrainz")
SCHEMA_PATH = ROOT / "schema" / "CreateTables.sql"
DUMP_DIR = ROOT / "extracted" / "mbdump"

SELECTED_TABLES = [
    "artist", "artist_credit", "artist_credit_name", "recording", "track",
    "medium", "release", "release_group", "isrc", "artist_alias",
    "recording_alias", "area", "iso_3166_1", "release_country",
    "release_unknown_country", "l_artist_artist", "l_artist_recording",
    "l_recording_recording", "link", "link_type", "genre", "artist_type",
    "release_group_primary_type", "release_group_secondary_type",
    "release_group_secondary_type_join",
]

# Treat quoted text and comments as single tokens so punctuation inside is inert.
TOKEN = re.compile(
    r"""'(?:''|[^'])*'|"(?:""|[^"])*"|--[^\n]*|/\*.*?\*/|[(),;]""",
    re.DOTALL,
)
CONSTRAINTS = {"CHECK", "CONSTRAINT", "PRIMARY", "FOREIGN", "UNIQUE", "EXCLUDE"}


def load_schema(path=SCHEMA_PATH):
    return Path(path).read_text(encoding="utf-8")


def extract_table_definition(sql, table_name):
    """Find the closing parenthesis paired with CREATE TABLE's opening one."""
    start = re.search(
        rf'^\s*CREATE\s+TABLE\s+"?{re.escape(table_name)}"?\s*\(',
        sql, re.MULTILINE | re.IGNORECASE,
    )
    if start is None:
        raise ValueError(f"Table definition not found: {table_name}")

    depth = 1
    for match in TOKEN.finditer(sql, start.end()):
        token = match.group()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                return sql[start.end():match.start()]
        elif token == ";":
            break
    raise ValueError(f"Unclosed CREATE TABLE: {table_name}")


def split_definitions(body):
    """Split only on commas outside nested expressions such as CHECK (...)."""
    depth = 0
    start = 0
    parts = []
    for match in TOKEN.finditer(body):
        token = match.group()
        if token.startswith(("--", "/*")):
            parts.extend([body[start:match.start()], " "])
            start = match.end()
        elif token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif token == "," and depth == 0:
            parts.append(body[start:match.start()])
            yield "".join(parts).strip()
            parts = []
            start = match.end()
    parts.append(body[start:])
    yield "".join(parts).strip()


def extract_columns(table_definition):
    columns = []
    seen = set()
    for item in split_definitions(table_definition):
        if not item:
            continue
        if item.split(maxsplit=1)[0].upper() in CONSTRAINTS:
            continue
        match = re.fullmatch(r'("[^"]+"|\w+)\s+(.+)', item, re.DOTALL)
        if not match:
            raise ValueError(f"Invalid column definition: {item!r}")
        name, definition = match.groups()
        name = name.strip('"')
        if name in seen:
            raise ValueError(f"Duplicate column: {name}")
        seen.add(name)
        columns.append({"name": name, "definition": definition})
    if not columns:
        raise ValueError("Table contains no columns.")
    return columns


def get_table_schema(sql, table_name):
    return extract_columns(extract_table_definition(sql, table_name))


def build_schema_catalog(path=SCHEMA_PATH):
    sql = load_schema(path)
    return {table: get_table_schema(sql, table) for table in SELECTED_TABLES}


def check_width(path, expected, sample):
    """Count raw tab separators, preserving empty fields at the end of a row."""
    checked = 0
    with path.open("rb") as rows:
        for checked, row in enumerate(islice(rows, sample), start=1):
            actual = row.count(b"\t") + 1
            if actual != expected:
                raise ValueError(f"row {checked}: expected {expected}, got {actual}")
    if checked == 0:
        raise ValueError("empty file, no rows to check")
    return checked


def main():
    parser = argparse.ArgumentParser(description="MusicDNA schema validation")
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--sample", type=int, default=0,
                        help="Check the first N rows per table (default: schema only)")
    args = parser.parse_args()
    if args.sample < 0:
        parser.error("--sample must be nonnegative")

    try:
        catalog = build_schema_catalog(args.schema)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("--- MUSICBRAINZ SCHEMA CATALOG ---")
    failed = 0
    for table, columns in catalog.items():
        line = f"{table}: {len(columns)} columns"
        if args.sample:
            try:
                n = check_width(args.dump / table, len(columns), args.sample)
                line += f" | PASS ({n} rows)"
            except (OSError, ValueError) as exc:
                failed += 1
                line += f" | FAIL ({exc})"
        print(line)

    print("\n--- RECORDING SCHEMA ---")
    for column in catalog["recording"]:
        print(f"{column['name']:20}{column['definition']}")
    print("\nTotal tables:", len(catalog))
    print("Total columns:", sum(map(len, catalog.values())))
    if args.sample:
        print(f"Sample width checks: {len(catalog) - failed}/{len(catalog)} passed")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
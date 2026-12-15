"""
EduPredict — copy_sqlite_to_postgres.py
════════════════════════════════════════════════════════════════════
One-time copy of the local SQLite database into PostgreSQL (e.g. Neon).

  1. Put your Neon connection string in .env:
       DATABASE_URL=postgresql://user:pass@ep-xxx.neon.tech/neondb?sslmode=require
  2. Run:  python copy_sqlite_to_postgres.py

Every table defined in database.py is created in PostgreSQL and filled
with the rows from instance/edupredict.db, in one transaction: if any
row fails, nothing is written. ID counters are then moved past the
copied rows so new records do not collide with old ones.

The target must be empty. Pass --replace to drop and re-create the
EduPredict tables there first (this deletes what is in them).
════════════════════════════════════════════════════════════════════
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import Integer, create_engine, func, inspect, select, text

from database import db, normalize_database_url

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SOURCE = os.path.join(BASE_DIR, "instance", "edupredict.db")
BATCH = 1000


def main():
    load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
    parser = argparse.ArgumentParser(description="Copy EduPredict data from SQLite to PostgreSQL.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="path to the SQLite file")
    parser.add_argument("--target", default=os.environ.get("DATABASE_URL", ""),
                        help="PostgreSQL URL (default: DATABASE_URL from .env)")
    parser.add_argument("--replace", action="store_true",
                        help="drop and re-create the EduPredict tables in the target first")
    args = parser.parse_args()

    target_url = normalize_database_url(args.target)
    if not target_url.startswith("postgresql"):
        sys.exit("  DATABASE_URL is not a PostgreSQL URL. Put your Neon connection string in .env first.")
    if not os.path.isfile(args.source):
        sys.exit(f"  SQLite file not found: {args.source}")

    source = create_engine(f"sqlite:///{args.source}")
    target = create_engine(target_url, pool_pre_ping=True)
    tables = db.metadata.sorted_tables        # parents before children, so foreign keys hold
    source_tables = set(inspect(source).get_table_names())

    print(f"  Source : {args.source}")
    print(f"  Target : {target.url.render_as_string(hide_password=True)}")

    if args.replace:
        db.metadata.drop_all(target)
        print("  Dropped existing EduPredict tables in the target.")
    db.metadata.create_all(target)

    with target.connect() as conn:
        not_empty = [t.name for t in tables if conn.execute(select(func.count()).select_from(t)).scalar()]
    if not_empty:
        sys.exit(f"  Target already has data in: {', '.join(not_empty)}.\n"
                 "  Run again with --replace to overwrite it.")

    copied = {}
    with source.connect() as src, target.begin() as dst:
        for table in tables:
            if table.name not in source_tables:
                copied[table.name] = 0
                continue
            # Only columns the SQLite table actually has; newer ones fall back to their defaults
            existing = {c["name"] for c in inspect(source).get_columns(table.name)}
            cols = [c for c in table.columns if c.name in existing]
            rows = [dict(r._mapping) for r in src.execute(select(*cols))]
            for i in range(0, len(rows), BATCH):
                dst.execute(table.insert(), rows[i:i + BATCH])
            copied[table.name] = len(rows)
            print(f"    {table.name:<20} {len(rows):>7,} rows")

        # Move each SERIAL counter past the highest copied id
        for table in tables:
            pk = list(table.primary_key.columns)
            if len(pk) == 1 and isinstance(pk[0].type, Integer):
                dst.execute(text(
                    f"SELECT setval(pg_get_serial_sequence('{table.name}', '{pk[0].name}'), "
                    f"COALESCE((SELECT MAX({pk[0].name}) FROM {table.name}), 1), "
                    f"(SELECT MAX({pk[0].name}) FROM {table.name}) IS NOT NULL)"))

    # Check the counts in the target match what was read
    with target.connect() as conn:
        bad = [t.name for t in tables
               if conn.execute(select(func.count()).select_from(t)).scalar() != copied[t.name]]
    if bad:
        sys.exit(f"  [ERROR] Row counts differ for: {', '.join(bad)}")
    skipped = sorted(source_tables - {t.name for t in tables})
    if skipped:
        print(f"  Skipped old tables with no model: {', '.join(skipped)}")
    print(f"  [OK] Copied {sum(copied.values()):,} rows. The app will now use PostgreSQL.")


if __name__ == "__main__":
    main()

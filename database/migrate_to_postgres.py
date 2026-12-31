"""One-way migration script from local SQLite to deployed PostgreSQL.

Supports ``--dry-run`` to inspect row counts without needing ``psycopg`` or a
live PostgreSQL instance. To execute a real migration in deployment:
    pip install "psycopg[binary]"
    DATABASE_URL=postgresql://... python -m database.migrate_to_postgres
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

from database.db import DEFAULT_DB_PATH

SCHEMA_PATH = Path(__file__).resolve().parent / "postgres_schema.sql"
TABLES_IN_ORDER: tuple[str, ...] = (
    "evaluation_runs",
    "evaluation_results",
    "trust_threshold_configs",
    "risk_findings",
    "mitigation_recommendations",
    "risk_status_history",
    "users",
    "audit_logs",
    "governance_reports",
)


def inspect_sqlite_counts(sqlite_path: Path) -> dict[str, int]:
    """Return row counts for each table present in the SQLite database."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        existing = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        return {
            table: (
                int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                if table in existing
                else 0
            )
            for table in TABLES_IN_ORDER
        }
    finally:
        conn.close()


def migrate_sqlite_to_postgres(
    sqlite_path: Path,
    database_url: str,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Apply PostgreSQL DDL and transfer all SQLite records."""
    counts = inspect_sqlite_counts(sqlite_path)
    if dry_run:
        return counts

    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install 'psycopg[binary]' to run live PostgreSQL migrations."
        ) from exc

    ddl = SCHEMA_PATH.read_text(encoding="utf-8")
    src = sqlite3.connect(str(sqlite_path))
    src.row_factory = sqlite3.Row
    try:
        with psycopg.connect(database_url) as dst:
            with dst.cursor() as cur:
                cur.execute(ddl)
                for table in TABLES_IN_ORDER:
                    rows = src.execute(f"SELECT * FROM {table}").fetchall()
                    if not rows:
                        continue
                    cols = list(rows[0].keys())
                    placeholders = ", ".join(["%s"] * len(cols))
                    col_list = ", ".join(cols)
                    sql = f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
                    for row in rows:
                        cur.execute(sql, [row[col] for col in cols])
            dst.commit()
    finally:
        src.close()
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate Verity AI SQLite DB to PostgreSQL.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--database-url", type=str, default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run and not args.database_url:
        raise SystemExit("Provide --database-url or set DATABASE_URL (or pass --dry-run).")

    counts = migrate_sqlite_to_postgres(args.sqlite, args.database_url, dry_run=args.dry_run)
    mode = "DRY RUN" if args.dry_run else "MIGRATED"
    print(f"[{mode}] Row counts from {args.sqlite}:")
    for table, count in counts.items():
        print(f"  - {table}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

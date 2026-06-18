#!/usr/bin/env python3
"""Run pending SQL migrations against the database in filename order."""

import asyncio
import os
import sys
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


async def run(database_url: str) -> None:
    conn = await asyncpg.connect(database_url)
    try:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename   TEXT        PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        applied = {
            row["filename"]
            for row in await conn.fetch("SELECT filename FROM schema_migrations")
        }

        pending = sorted(MIGRATIONS_DIR.glob("*.sql"))
        if not pending:
            print("No migration files found.")
            return

        ran = 0
        for path in pending:
            if path.name in applied:
                print(f"  skip   {path.name}")
                continue
            print(f"  apply  {path.name} ...", end=" ", flush=True)
            await conn.execute(path.read_text())
            await conn.execute(
                "INSERT INTO schema_migrations (filename) VALUES ($1)", path.name
            )
            print("done")
            ran += 1

        print(f"\n{ran} migration(s) applied.")
    finally:
        await conn.close()


if __name__ == "__main__":
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("ERROR: DATABASE_URL is not set", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run(url))

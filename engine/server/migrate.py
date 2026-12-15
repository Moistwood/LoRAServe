"""Apply SQL migrations to the LoraServe Postgres database.

Usage::

    python -m engine.server.migrate [--database-url postgresql://...]

Migrations are plain ``*.sql`` files in the repository ``migrations/``
directory, applied in filename order inside one transaction each and recorded
in ``schema_migrations``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def apply_migrations(
    database_url: str, migrations_dir: str | Path | None = None
) -> list[str]:
    """Apply pending migrations and return the versions that were applied."""
    directory = Path(migrations_dir) if migrations_dir is not None else MIGRATIONS_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"migrations directory not found: {directory}")
    files = sorted(directory.glob("*.sql"))
    applied: list[str] = []
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version text PRIMARY KEY, "
            "applied_at timestamptz NOT NULL DEFAULT now())"
        )
        conn.commit()
        for path in files:
            version = path.stem
            cur = conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = %s", (version,)
            )
            if cur.fetchone() is not None:
                continue
            sql = path.read_text(encoding="utf-8")
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
                )
            applied.append(version)
    return applied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m engine.server.migrate")
    parser.add_argument(
        "--database-url",
        default=None,
        help="Postgres DSN (defaults to LORASERVE_DATABASE_URL / settings).",
    )
    args = parser.parse_args(argv)
    url = args.database_url
    if url is None:
        from engine.server.config import ServerSettings

        url = ServerSettings().database_url
    applied = apply_migrations(url)
    print(
        f"applied {len(applied)} migration(s): "
        f"{', '.join(applied) if applied else 'none'}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())

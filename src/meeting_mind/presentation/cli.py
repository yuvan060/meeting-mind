"""Meeting Mind CLI Entrypoint (`init-db`, `serve`, `mcp`)."""

import argparse
import asyncio
from pathlib import Path
import sys

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
import uvicorn

from meeting_mind.infrastructure.config import Settings


def _run_async_selector(coro) -> None:
    """
    Execute an async coroutine using SelectorEventLoop on Windows ([HIGH-4]).
    Bypasses Uvicorn >= 0.36.0's ProactorEventLoop factory default so psycopg async works cleanly.
    """
    if sys.platform == "win32":
        asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(coro)


async def init_db(reset: bool = False) -> None:
    settings = Settings()
    params = conninfo_to_dict(settings.DATABASE_URL)
    dbname = str(params.get("dbname") or "meeting_mind")
    params.setdefault("dbname", dbname)

    default_params = dict(params)
    default_params["dbname"] = "postgres"

    async with await psycopg.AsyncConnection.connect(**default_params, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
            if not await cur.fetchone():
                print(f"Creating database '{dbname}'...")
                await cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))

    schema_path = (
        Path(__file__).resolve().parent.parent
        / "infrastructure"
        / "persistence"
        / "postgres"
        / "schema.sql"
    )
    schema_sql = schema_path.read_text(encoding="utf-8")

    async with await psycopg.AsyncConnection.connect(**params, autocommit=True) as conn:
        async with conn.cursor() as cur:
            if reset:
                print("Resetting existing tables (DROP TABLE IF EXISTS)...")
                await cur.execute(
                    "DROP TABLE IF EXISTS chunks, meeting_participants, participants, meetings CASCADE;"
                )
            print(f"Applying schema from {schema_path}...")
            await cur.execute(schema_sql)
            print("Database schema ready!")


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(prog="meeting-mind", description="Meeting Intelligence Platform")
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    init_parser = subparsers.add_parser("init-db", help="Initialize PostgreSQL schema")
    init_parser.add_argument("--reset", action="store_true", help="Drop existing tables before applying schema")

    serve_parser = subparsers.add_parser("serve", help="Start FastAPI server (single ML + DB host)")
    serve_parser.add_argument("--host", default=settings.HOST)
    serve_parser.add_argument("--port", type=int, default=settings.PORT)

    subparsers.add_parser("mcp", help="Start thin stdio MCP server forwarding to FastAPI")

    args = parser.parse_args()
    if args.command == "init-db":
        _run_async_selector(init_db(reset=args.reset))
    elif args.command == "serve":
        print(f"Starting Meeting Mind API on http://{args.host}:{args.port} ...")
        config = uvicorn.Config(
            "meeting_mind.presentation.api.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=False,
        )
        server = uvicorn.Server(config)
        _run_async_selector(server.serve())
    elif args.command == "mcp":
        from meeting_mind.presentation.mcp.server import main as mcp_main

        mcp_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

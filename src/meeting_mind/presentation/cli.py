"""Meeting Mind CLI Entrypoint (`init-db`, `serve`, `mcp`)."""

import argparse
import asyncio
from pathlib import Path
import sys

import psycopg
from psycopg.conninfo import conninfo_to_dict
import uvicorn

from meeting_mind.infrastructure.config import Settings

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def init_db(reset: bool = False) -> None:
    settings = Settings()
    params = conninfo_to_dict(settings.DATABASE_URL)
    dbname = params.get("dbname", "meeting_mind")

    default_params = dict(params)
    default_params["dbname"] = "postgres"

    async with await psycopg.AsyncConnection.connect(**default_params, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
            if not await cur.fetchone():
                print(f"Creating database '{dbname}'...")
                await cur.execute(f"CREATE DATABASE {dbname};")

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
        asyncio.run(init_db(reset=args.reset))
    elif args.command == "serve":
        print(f"Starting Meeting Mind API on http://{args.host}:{args.port} ...")
        # loop="asyncio" respects WindowsSelectorEventLoopPolicy for psycopg async
        uvicorn.run(
            "meeting_mind.presentation.api.app:app",
            host=args.host,
            port=args.port,
            reload=False,
            loop="asyncio",
        )
    elif args.command == "mcp":
        from meeting_mind.presentation.mcp.server import main as mcp_main

        mcp_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

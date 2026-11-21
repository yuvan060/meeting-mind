"""
Meeting Mind CLI Entrypoint
"""

import argparse
import asyncio
import sys
import uvicorn

from meeting_mind.config import settings
from meeting_mind.db.connection import db

async def init_db():
    print(f"Connecting to database {settings.DATABASE_URL.split('@')[-1]}...")
    await db.connect()
    with open("src/meeting_mind/db/schema.sql", "r") as f:
        schema_sql = f.read()
    
    async with db.get_connection() as conn:
        print("Applying schema.sql...")
        await conn.execute(schema_sql)
        print("Database schema successfully initialized!")
    await db.disconnect()

def main():
    parser = argparse.ArgumentParser(prog="meeting-mind", description="Meeting Intelligence Platform")
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # init-db
    subparsers.add_parser("init-db", help="Initialize PostgreSQL schema and tables")

    # serve
    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI REST server")
    serve_parser.add_argument("--host", default=settings.HOST, help="Host address")
    serve_parser.add_argument("--port", type=int, default=settings.PORT, help="Port number")

    # mcp
    subparsers.add_parser("mcp", help="Run stdio MCP server for LLM agents")

    args = parser.parse_args()

    if args.command == "init-db":
        asyncio.run(init_db())
    elif args.command == "serve":
        print(f"Starting Meeting Mind REST API on {args.host}:{args.port}...")
        uvicorn.run("meeting_mind.api.app:app", host=args.host, port=args.port, reload=False)
    elif args.command == "mcp":
        from meeting_mind.mcp.server import main as mcp_main
        mcp_main()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

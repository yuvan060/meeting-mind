import asyncio
import os
import sys
from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict
import psycopg

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

env = dotenv_values("D:/workspace/meeting-mind/.env")
raw_url = env.get("DATABASE_URL", "")
params = conninfo_to_dict(raw_url)

dbname = params.get("dbname", "meeting_mind")
default_params = dict(params)
default_params["dbname"] = "postgres"

async def main():
    host = params.get("host")
    port = params.get("port")
    print(f"Connecting to PostgreSQL server at {host}:{port}...")

    # Step 1: Connect to default postgres DB
    async with await psycopg.AsyncConnection.connect(**default_params, autocommit=True) as conn:
        print("Connected to PostgreSQL successfully!")
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
            if not await cur.fetchone():
                print(f"Database '{dbname}' does not exist. Creating it...")
                await cur.execute(f"CREATE DATABASE {dbname};")
                print(f"Database '{dbname}' created successfully!")
            else:
                print(f"Database '{dbname}' already exists.")

    # Step 2: Connect to meeting_mind DB and apply schema
    print(f"Connecting to '{dbname}' and applying schema.sql...")
    with open("D:/workspace/meeting-mind/src/meeting_mind/db/schema.sql", "r") as f:
        schema_sql = f.read()

    async with await psycopg.AsyncConnection.connect(**params, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute(schema_sql)
            print("Schema applied successfully!")
            await cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
            ext = await cur.fetchone()
            print(f"pgvector extension verified: {ext[0]} (version {ext[1]})")
            await cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
            tables = [r[0] for r in await cur.fetchall()]
            print(f"Tables created in '{dbname}': {tables}")

if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import os
import psycopg

# Try common passwords or trust auth
passwords_to_try = [
    os.environ.get("PGPASSWORD", "postgres"),
    "admin",
    "root",
    "password",
    ""
]

async def check():
    for pwd in passwords_to_try:
        url = f"postgresql://postgres:{pwd}@localhost:5432/postgres"
        try:
            conn = await psycopg.AsyncConnection.connect(url, connect_timeout=3)
            print(f"Connected successfully with password: {'<empty>' if not pwd else pwd}")
            async with conn.cursor() as cur:
                await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                await cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                version = await cur.fetchone()
                print(f"pgvector version installed in PostgreSQL 16: {version[0]}")
            await conn.close()
            return pwd
        except Exception as e:
            # print(f"Attempt failed for password '{pwd}': {e}")
            pass
    print("Could not connect with standard test passwords.")
    return None

if __name__ == "__main__":
    asyncio.run(check())

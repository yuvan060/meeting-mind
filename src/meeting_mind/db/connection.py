"""
Database Connection & Pool Management (ADR-005)
Uses psycopg 3 with pgvector registration.
"""

import logging
import sys
import asyncio
from typing import Optional
from contextlib import asynccontextmanager
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from meeting_mind.config import settings

# On Windows, psycopg async requires SelectorEventLoop instead of default ProactorEventLoop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

logger = logging.getLogger(__name__)

class Database:
    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or settings.DATABASE_URL
        self.pool: Optional[AsyncConnectionPool] = None

    async def connect(self):
        """
        Initializes the async connection pool and registers pgvector.
        """
        if self.pool is not None:
            return

        logger.info(f"Connecting to database: {self.db_url.split('@')[-1]}")
        self.pool = AsyncConnectionPool(
            conninfo=self.db_url,
            min_size=1,
            max_size=10,
            open=False
        )
        await self.pool.open()

        # Test connection & register pgvector extension type handlers
        async with self.pool.connection() as conn:
            try:
                await register_vector_async(conn)
            except Exception as e:
                logger.warning(f"pgvector extension handler registration notice: {e}")

    async def disconnect(self):
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("Database pool closed.")

    @asynccontextmanager
    async def get_connection(self):
        if self.pool is None:
            await self.connect()
        async with self.pool.connection() as conn:
            conn.row_factory = dict_row
            yield conn

db = Database()

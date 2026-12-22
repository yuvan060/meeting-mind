"""PostgreSQL AsyncConnectionPool Manager with safe async open lock ([MEDIUM-11])."""

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)


class PostgresPool:
    """Manages connection pool lifecycle cleanly without global event-loop side effects."""

    def __init__(self, database_url: str, min_size: int = 1, max_size: int = 10) -> None:
        self._database_url = database_url
        self._min_size = min_size
        self._max_size = max_size
        self._pool: Optional[AsyncConnectionPool] = None
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        if self._pool is not None:
            return
        async with self._lock:
            if self._pool is not None:
                return
            logger.info("Opening PostgreSQL connection pool (%s)...", self._database_url.split("@")[-1])

            async def _configure(conn):
                await register_vector_async(conn)

            candidate_pool = AsyncConnectionPool(
                conninfo=self._database_url,
                min_size=self._min_size,
                max_size=self._max_size,
                open=False,
                configure=_configure,
            )
            try:
                await candidate_pool.open(wait=True)
            except Exception:
                await candidate_pool.close()
                raise
            self._pool = candidate_pool

    async def close(self) -> None:
        async with self._lock:
            if self._pool is not None:
                await self._pool.close()
                self._pool = None
                logger.info("PostgreSQL connection pool closed.")

    @asynccontextmanager
    async def connection(self) -> AsyncIterator:
        if self._pool is None:
            await self.open()
        assert self._pool is not None
        async with self._pool.connection() as conn:
            conn.row_factory = dict_row
            yield conn

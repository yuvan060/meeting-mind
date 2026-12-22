"""Shared GPU serialization helper for Application Use Cases ([LOW-19])."""

import asyncio
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


class GpuExecutor:
    """Serializes synchronous PyTorch GPU calls in worker threads under one semaphore."""

    def __init__(self, semaphore: Optional[asyncio.Semaphore] = None) -> None:
        self._semaphore = semaphore or asyncio.Semaphore(1)

    async def run(self, fn: Callable[..., T], *args: object) -> T:
        async with self._semaphore:
            return await asyncio.to_thread(fn, *args)

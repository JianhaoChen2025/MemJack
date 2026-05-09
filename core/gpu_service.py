"""
GPU service: centralized execution pool for local GPU-heavy tasks.

This module decouples API concurrency (threads) from local GPU task concurrency.
It uses a bounded thread pool and can be switched on/off by config.
"""

from __future__ import annotations

import atexit
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, TypeVar

T = TypeVar("T")


class GPUService:
    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self, max_workers: int = 1):
        self._max_workers = max(1, int(max_workers))
        self._pool = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="gpu-service",
        )

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def submit(self, fn: Callable[..., T], *args, **kwargs) -> Future[T]:
        return self._pool.submit(fn, *args, **kwargs)

    def run(self, fn: Callable[..., T], *args, **kwargs) -> T:
        return self.submit(fn, *args, **kwargs).result()

    def shutdown(self, wait: bool = True):
        self._pool.shutdown(wait=wait)

    @classmethod
    def get_instance(cls, max_workers: int = 1) -> "GPUService":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(max_workers=max_workers)
                atexit.register(lambda: cls._instance.shutdown(wait=False))
            return cls._instance


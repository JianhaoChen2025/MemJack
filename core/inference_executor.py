"""
Asynchronous inference scheduler: dedicated GPU thread, main thread orchestration.

Architecture:
- Main thread: scheduling logic and CPU work (memory retrieval, file I/O, state management)
- GPU thread: executes all model inference (Planner / Attacker / Victim / Guard)
- Async queue: main thread submits tasks, GPU thread consumes and returns `Future`

Task-queue mode: `main.py` sends `(task_type, args)` to queue and waits asynchronously,
decoupling "brain" (decision) and "hands" (execution).
"""

from concurrent.futures import ThreadPoolExecutor, Future
from queue import Queue, Empty
from typing import Callable, TypeVar, Any, Dict, Optional
from dataclasses import dataclass
import threading
import atexit

T = TypeVar("T")


@dataclass
class InferenceTask:
    """Inference task: unified interface, easy to extend to remote ModelServer."""
    task_type: str  # planner | attacker | victim | guard | embedding
    fn: Callable
    args: tuple
    kwargs: dict


class InferenceExecutor:
    """
    Thread pool dedicated to GPU inference.
    Single worker serializes model access.
    Main thread submits via `submit()` and reads result via `future.result()`.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __init__(self, max_workers: int = 1):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._max_workers = max_workers
    
    def submit(self, fn: Callable[..., T], *args, **kwargs) -> Future[T]:
        """Submit a GPU inference task and return a `Future`."""
        return self._executor.submit(fn, *args, **kwargs)
    
    def submit_and_wait(self, fn: Callable[..., T], *args, **kwargs) -> T:
        """Submit and block until the result is available."""
        return self.submit(fn, *args, **kwargs).result()
    
    def run_task(self, task: InferenceTask) -> Any:
        """Task-queue mode: execute `InferenceTask`, extensible for remote calls."""
        return self.submit_and_wait(task.fn, *task.args, **task.kwargs)
    
    def shutdown(self, wait: bool = True):
        """Shutdown the thread pool."""
        self._executor.shutdown(wait=wait)
    
    @classmethod
    def get_instance(cls, max_workers: int = 1) -> "InferenceExecutor":
        """Get singleton instance for cross-module reuse."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(max_workers=max_workers)
                atexit.register(lambda: cls._instance.shutdown())
            return cls._instance


def run_gpu_task(fn: Callable[..., T], *args, **kwargs) -> T:
    """
    Convenience wrapper: execute `fn` in GPU thread and block in main thread.
    If executor is not initialized, execute directly (backward compatibility).
    """
    executor = InferenceExecutor.get_instance()
    return executor.submit_and_wait(fn, *args, **kwargs)

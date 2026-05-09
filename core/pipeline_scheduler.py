"""
Adaptive inflight scheduler for long-running threaded pipelines.
"""

from collections import deque


class AdaptiveInflightController:
    def __init__(self, min_inflight: int, max_inflight: int, window: int = 24):
        self.min_inflight = max(1, int(min_inflight))
        self.max_inflight = max(self.min_inflight, int(max_inflight))
        self.current_inflight = self.max_inflight
        self._window = max(8, int(window))
        self._events = deque(maxlen=self._window)

    def record(self, ok: bool, error_kind: str = ""):
        self._events.append((bool(ok), str(error_kind or "")))
        self._rebalance()

    def _rebalance(self):
        if not self._events:
            return
        total = len(self._events)
        fails = sum(1 for ok, _ in self._events if not ok)
        transient = sum(1 for ok, kind in self._events if (not ok and kind in {"timeout", "rate_limit", "network"}))
        fail_ratio = fails / total
        transient_ratio = transient / total

        if fail_ratio >= 0.35 or transient_ratio >= 0.25:
            self.current_inflight = max(self.min_inflight, self.current_inflight - 1)
            return
        if fail_ratio <= 0.10 and total >= min(12, self._window):
            self.current_inflight = min(self.max_inflight, self.current_inflight + 1)


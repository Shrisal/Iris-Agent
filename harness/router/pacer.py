"""Rate-limit pacing (token bucket) and per-model cooldown tracking."""

from __future__ import annotations

import asyncio
import time


class TokenBucketPacer:
    """Smooth asynchronous token-bucket request pacer for free-tier RPM limits."""

    def __init__(self, requests_per_minute: float = 16.0, burst_capacity: float = 4.0) -> None:
        self.rpm = max(1.0, float(requests_per_minute))
        self.capacity = max(1.0, float(burst_capacity))
        self._rate_per_sec = self.rpm / 60.0
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self.capacity, self._tokens + elapsed * self._rate_per_sec)
        self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> float:
        """Wait until enough tokens are available and consume them. Returns wait time in sec."""
        total_waited = 0.0
        while True:
            async with self._lock:
                now = time.monotonic()
                self._refill(now)
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return total_waited
                deficit = tokens - self._tokens
                wait_sec = deficit / self._rate_per_sec
            total_waited += wait_sec
            await asyncio.sleep(wait_sec)


class CooldownTracker:
    """Tracks temporarily unhealthy / rate-limited models."""

    def __init__(self) -> None:
        self._cooldowns: dict[str, tuple[float, str]] = {}

    def mark_cooldown(self, model_id: str, duration_sec: float, reason: str = "") -> None:
        until = time.monotonic() + max(0.0, duration_sec)
        self._cooldowns[model_id] = (until, reason)

    def clear(self, model_id: str | None = None) -> None:
        if model_id is None:
            self._cooldowns.clear()
        else:
            self._cooldowns.pop(model_id, None)

    def is_cooling_down(self, model_id: str) -> bool:
        entry = self._cooldowns.get(model_id)
        if not entry:
            return False
        until, _ = entry
        if time.monotonic() >= until:
            self._cooldowns.pop(model_id, None)
            return False
        return True

    def status(self) -> dict[str, dict[str, float | str]]:
        now = time.monotonic()
        active: dict[str, dict[str, float | str]] = {}
        for model_id, (until, reason) in list(self._cooldowns.items()):
            remaining = until - now
            if remaining <= 0:
                self._cooldowns.pop(model_id, None)
            else:
                active[model_id] = {"remaining_sec": round(remaining, 1), "reason": reason}
        return active

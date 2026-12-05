"""Process-wide Sandbox concurrency pool with cleanup permit handoff."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Callable


class SandboxPool:
    """Bounds concurrent sandboxes per event loop and retains permits during async cleanup."""

    def __init__(self, max_concurrency: int) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.max_concurrency = max_concurrency
        self._semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary()
        )
        self._held_by_cleanup: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, int] = weakref.WeakKeyDictionary()

    def semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphores[loop] = semaphore
        return semaphore

    def held_by_cleanup(self) -> int:
        """Number of permits on the running loop currently held by background cleanup."""
        return self._held_by_cleanup.get(asyncio.get_running_loop(), 0)

    def hold_for_cleanup(self) -> Callable[[], None]:
        """Transfer one acquired permit to a background cleanup task until released."""
        loop = asyncio.get_running_loop()
        semaphore = self.semaphore()
        self._held_by_cleanup[loop] = self._held_by_cleanup.get(loop, 0) + 1
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._held_by_cleanup[loop] = max(0, self._held_by_cleanup.get(loop, 1) - 1)
            semaphore.release()

        return release


TCloudSandboxPool = SandboxPool

__all__ = ["SandboxPool", "TCloudSandboxPool"]

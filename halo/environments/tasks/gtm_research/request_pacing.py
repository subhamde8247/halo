"""Request pacing for the live research tools: sliding-window rate limiters (in-process, or shared across processes
through a locked directory), the cross-process Workday pacer with its Cloudflare cooling markers, and the deadline a
tool call's waits and requests must finish by, which ``call_deadline`` sets for every request the call makes."""

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import httpx

from halo.environments.tasks.gtm_research.disk_cache import save_json

# A request is not started with less time than this left before its call's deadline.
MIN_REQUEST_S = 1.0
# Lock and state files of the cross-process limiters and pacers live under the local temp directory, in a
# subdirectory per logical directory.
PACING_STATE_ROOT = "gtm_pacing"


class RateLimited(Exception):
    """A provider kept answering 429 or 5xx, or pacing would pass the call's budget; transient, so nothing is
    cached."""


class DeadlineExceeded(httpx.TimeoutException):
    """The tool call's deadline passed, or too little of it is left to start a request."""


@dataclass(frozen=True)
class Deadline:
    """A point on ``clock`` that a tool call's waits and requests must finish by."""

    at: float
    clock: Callable[[], float] = time.monotonic

    @classmethod
    def after(cls, seconds: float, clock: Callable[[], float] = time.monotonic) -> Self:
        return cls(clock() + seconds, clock)

    def remaining(self) -> float:
        return self.at - self.clock()


_call_deadline: ContextVar[Deadline | None] = ContextVar("gtm_research_call_deadline", default=None)


@contextmanager
def call_deadline(seconds: float, clock: Callable[[], float] = time.monotonic) -> Iterator[Deadline]:
    """Bind the deadline every request inside the block must finish by: ``seconds`` from now, or an enclosing call's
    deadline when that one is earlier."""
    deadline = Deadline.after(seconds, clock)
    outer = _call_deadline.get()
    if outer is not None and outer.remaining() <= seconds:
        deadline = outer
    token = _call_deadline.set(deadline)
    try:
        yield deadline
    finally:
        _call_deadline.reset(token)


def get_call_deadline() -> Deadline | None:
    return _call_deadline.get()


def request_timeout(per_request_s: float) -> float:
    """``per_request_s`` cut to what is left of the bound deadline. Raises ``DeadlineExceeded`` when less than
    ``MIN_REQUEST_S`` is left."""
    deadline = _call_deadline.get()
    if deadline is None:
        return per_request_s
    left = deadline.remaining()
    if left < MIN_REQUEST_S:
        raise DeadlineExceeded("the tool call's time limit passed before this request could start")
    return min(per_request_s, left)


def resolve_state_dir(directory: Path) -> Path:
    """The local directory holding the lock and state files for the logical ``directory``. ``flock`` on a network or
    FUSE mount, where the cache directory may sit, can fail or hang, so they live under the local temp directory, one
    subdirectory per absolute path: every process on the host naming the same directory shares them."""
    digest = hashlib.sha256(os.path.abspath(directory).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / PACING_STATE_ROOT / f"{directory.name}-{digest}"


class SlidingWindowLimiter:
    """At most ``max_calls`` acquisitions in any ``period_s`` window, across the threads of one process."""

    def __init__(
        self,
        max_calls: int,
        period_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.max_calls = max_calls
        self.period_s = period_s
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, max_wait_s: float = float("inf")) -> float:
        """Block until a call is allowed, record it, and return the seconds spent waiting. Raises ``RateLimited``
        instead of waiting past ``max_wait_s`` in total."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self.period_s:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return waited
                wait = self.period_s - (now - self._calls[0])
            _reject_wait_past(waited, wait, max_wait_s)
            # Sleep outside the lock so other threads can still check the window.
            self._sleep(wait)
            waited += wait


def _reject_wait_past(waited: float, wait: float, max_wait_s: float) -> None:
    if waited + wait > max_wait_s:
        raise RateLimited(
            f"the rate limit allows the next request in {wait:.0f}s, past the {max_wait_s:.0f}s wait cap"
        )


@contextmanager
def _locked_dir(directory: Path, thread_lock: threading.Lock) -> Iterator[None]:
    """Hold ``thread_lock`` and an exclusive ``flock`` on ``<directory>/lock``, creating the directory. The thread lock
    is needed too, since one process's own flocks do not exclude each other on every platform; when the directory or
    its flock is unavailable, the thread lock alone guards the block, so pacing holds within the process."""
    with thread_lock, contextlib.ExitStack() as stack:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(directory / "lock", os.O_RDWR | os.O_CREAT, 0o644)
            stack.callback(os.close, lock_fd)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        yield


class FileWindowLimiter:
    """``SlidingWindowLimiter`` shared by every process that names the same directory: each acquisition reads the recent
    call times from ``calls.json`` in ``resolve_state_dir(directory)`` under its lock and records its own when the
    window has room. Times are wall-clock seconds, which every process shares."""

    def __init__(
        self,
        directory: Path,
        max_calls: int,
        period_s: float,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.directory = directory
        self.state_dir = resolve_state_dir(directory)
        self.max_calls = max_calls
        self.period_s = period_s
        self._clock = clock
        self._sleep = sleep
        self._thread_lock = threading.Lock()

    def acquire(self, max_wait_s: float = float("inf")) -> float:
        """Block until a call is allowed, record it, and return the seconds spent waiting. Raises ``RateLimited``
        instead of waiting past ``max_wait_s`` in total."""
        waited = 0.0
        while True:
            wait = self._try()
            if wait == 0.0:
                return waited
            _reject_wait_past(waited, wait, max_wait_s)
            self._sleep(wait)
            waited += wait

    def _try(self) -> float:
        """Record a call and return 0 when the window has room, else the seconds to wait."""
        calls_path = self.state_dir / "calls.json"
        with _locked_dir(self.state_dir, self._thread_lock):
            try:
                calls = [float(t) for t in json.loads(calls_path.read_text())]
            except (OSError, ValueError, TypeError):
                calls = []
            now = self._clock()
            calls = sorted(t for t in calls if now - t < self.period_s)
            if len(calls) < self.max_calls:
                calls.append(now)
                with contextlib.suppress(OSError):
                    save_json(calls_path, calls)
                return 0.0
            return max(0.01, self.period_s - (now - calls[0]))


RateLimiter = SlidingWindowLimiter | FileWindowLimiter


class WorkdayPacer:
    """Spaces Workday requests across every process that names the same directory, since concurrent episodes' combined
    bursts are what set off Cloudflare's challenge. ``state.json`` in ``resolve_state_dir(directory)`` keeps the last
    request to any Workday host, the last to each host, and a per-host "cooling until" time ``cool`` sets after a
    challenge; a request waits out all three. Times are wall-clock seconds."""

    def __init__(
        self,
        directory: Path,
        global_interval_s: float,
        host_interval_s: float,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.directory = directory
        self.state_dir = resolve_state_dir(directory)
        self.global_interval_s = global_interval_s
        self.host_interval_s = host_interval_s
        self._clock = clock
        self._sleep = sleep
        self._thread_lock = threading.Lock()

    def acquire(self, host: str, max_wait_s: float = float("inf")) -> float:
        """Block until a request to ``host`` is allowed, record it, and return the seconds spent waiting. Raises
        ``RateLimited`` instead of waiting past ``max_wait_s`` in total."""
        waited = 0.0
        while True:
            wait = self._try(host)
            if wait == 0.0:
                return waited
            if waited + wait > max_wait_s:
                cooling = self.cooling_until(host)
                reason = (
                    "is cooling down after a Cloudflare challenge"
                    if cooling is not None and cooling > self._clock()
                    else "is being paced"
                )
                raise RateLimited(
                    f"Workday host {host} {reason}; the next request is allowed in {wait:.0f}s, past this call's time "
                    "budget"
                )
            self._sleep(wait)
            waited += wait

    def cool(self, host: str, seconds: float) -> float:
        """Hold every process's requests to ``host`` for ``seconds`` from now; a later marker already set wins. Returns
        the cooling end."""
        with _locked_dir(self.state_dir, self._thread_lock):
            state = self._read()
            now = self._clock()
            entry = state["hosts"].get(host) or {}
            until = max(float(entry.get("cool_until", 0)), now + seconds)
            state["hosts"][host] = {**entry, "cool_until": until}
            self._write(state, now)
            return until

    def cooling_until(self, host: str) -> float | None:
        """The time ``host``'s cooling marker ends, or ``None`` when it has none."""
        with _locked_dir(self.state_dir, self._thread_lock):
            entry = self._read()["hosts"].get(host) or {}
        until = entry.get("cool_until")
        return float(until) if until is not None else None

    def _read(self) -> dict[str, Any]:
        try:
            state = json.loads((self.state_dir / "state.json").read_text())
        except (OSError, ValueError):
            return {"last": 0.0, "hosts": {}}
        if not isinstance(state, dict) or not isinstance(state.get("hosts"), dict):
            return {"last": 0.0, "hosts": {}}
        return state

    def _write(self, state: dict[str, Any], now: float) -> None:
        # Drop hosts whose spacing and cooling are both over, so the file stays small.
        state["hosts"] = {
            h: v
            for h, v in state["hosts"].items()
            if float(v.get("cool_until", 0)) > now or now - float(v.get("last", 0)) < self.host_interval_s
        }
        with contextlib.suppress(OSError):
            save_json(self.state_dir / "state.json", state)

    def _try(self, host: str) -> float:
        """Record a request to ``host`` and return 0 when one is allowed now, else the seconds to wait."""
        with _locked_dir(self.state_dir, self._thread_lock):
            state = self._read()
            now = self._clock()
            entry = state["hosts"].get(host) or {}
            ready = max(
                float(state.get("last", 0)) + self.global_interval_s,
                float(entry.get("last", 0)) + self.host_interval_s,
                float(entry.get("cool_until", 0)),
            )
            if now < ready:
                return max(0.01, ready - now)
            state["last"] = now
            state["hosts"][host] = {**entry, "last": now}
            self._write(state, now)
            return 0.0

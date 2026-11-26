"""Process-wide budget for open body-file *read* handles.

Every place that reads body bytes streams through :class:`BudgetedReader`:
product downloads, shard downloads, the web trial fetch (which is a real
loopback HTTP request served by this same process), publish verification and
merged-body construction all share one :class:`HandleBudget`.

Design
------
* A read acquires a permit, opens the body, reads at most ``MAX_PREFETCH``
  (1 MiB) bytes into an in-memory buffer and releases the permit *before* the
  bytes are handed to the caller.  While an HTTP response is paused (blocked
  writing to a slow client) it therefore holds no handle and no quota.
* Lowering the limit revokes permits immediately until the number of live
  handles is within the new limit; :meth:`HandleBudget.set_limit` only returns
  once those handles have actually been closed.  It never waits for an HTTP
  response to finish.  A reader whose permit was revoked simply re-acquires a
  permit and re-opens the body at its logical offset the next time it needs
  bytes, so a paused download continues byte-for-byte with the release it
  pinned.
* The prefetch buffer is a plain ``bytes`` object.  Prefetched body bytes are
  never spooled to a temporary file.
* Permits are released in ``finally`` blocks, so a broken connection or a
  read/write error gives the quota straight back.
* Reclaiming a body (:meth:`HandleBudget.invalidate_body`) revokes any permit
  still open on it, so a reclaimed body cannot keep occupying a slot.
* The cap counts *readers*; a reader that is between prefetches (for example a
  response stalled on a slow client) holds neither a handle nor a slot, so a
  paused download never blocks an operator from lowering the cap.
"""

from __future__ import annotations

import threading
from typing import Callable

DEFAULT_HANDLE_LIMIT = 32
MIN_HANDLE_LIMIT = 1
MAX_HANDLE_LIMIT = 1024

#: At most one mebibyte of body bytes is prefetched per permit acquisition.
MAX_PREFETCH = 1024 * 1024


class PermitRevoked(Exception):
    """The permit was revoked by a limit change or a body reclaim.

    Readers catch this and retry after acquiring a fresh permit.  It never
    escapes :class:`BudgetedReader`.
    """


class BodyReadPermit:
    """One open body file counted against the process-wide budget.

    Creating a permit through :meth:`HandleBudget.acquire` reserves a slot
    before the file is opened, so the number of open files can never exceed
    the limit.  ``read``/``seek`` take a per-permit lock; revocation takes the
    same lock and closes the file, so a control thread can safely close a
    handle that a reader is using.
    """

    def __init__(self, budget: "HandleBudget", body_id: str) -> None:
        self._budget = budget
        self.body_id = body_id
        self._lock = threading.Lock()
        self._fh = None
        self._revoked = False
        self._released = False

    # -- reader side -----------------------------------------------------
    def _attach(self, fh) -> None:
        with self._lock:
            if self._revoked:
                fh.close()
                raise PermitRevoked()
            self._fh = fh

    @property
    def revoked(self) -> bool:
        with self._lock:
            return self._revoked

    @property
    def open(self) -> bool:
        with self._lock:
            return self._fh is not None

    def seek(self, offset: int) -> None:
        with self._lock:
            if self._revoked or self._fh is None:
                raise PermitRevoked()
            self._fh.seek(offset)

    def read(self, size: int) -> bytes:
        with self._lock:
            if self._revoked or self._fh is None:
                raise PermitRevoked()
            return self._fh.read(size)

    def release(self) -> None:
        """Close the file (if still open) and return the slot."""
        with self._lock:
            if self._released:
                return
            self._released = True
            fh = self._fh
            self._fh = None
        if fh is not None:
            try:
                fh.close()
            except OSError:  # pragma: no cover - defensive
                pass
        self._budget._release(self)

    # -- control side ----------------------------------------------------
    def _revoke(self) -> None:
        with self._lock:
            self._revoked = True
            fh = self._fh
            self._fh = None
        if fh is not None:
            try:
                fh.close()
            except OSError:  # pragma: no cover - defensive
                pass


class HandleBudget:
    """Counts and caps body read handles for one process."""

    def __init__(self, limit: int = DEFAULT_HANDLE_LIMIT) -> None:
        self._cond = threading.Condition()
        self._limit = _validate_limit(limit)
        # Insertion-ordered so revocation can prefer the newest permits.
        self._permits: dict[int, BodyReadPermit] = {}
        self._by_body: dict[str, list[BodyReadPermit]] = {}
        self._total_opens = 0
        self._total_revocations = 0

    # -- accounting ------------------------------------------------------
    @property
    def limit(self) -> int:
        with self._cond:
            return self._limit

    @property
    def in_use(self) -> int:
        with self._cond:
            return len(self._permits)

    @property
    def total_opens(self) -> int:
        with self._cond:
            return self._total_opens

    def snapshot(self) -> dict:
        with self._cond:
            return {
                "limit": self._limit,
                "in_use": len(self._permits),
                "max_prefetch": MAX_PREFETCH,
                "total_opens": self._total_opens,
                "revocations": self._total_revocations,
            }

    # -- control ---------------------------------------------------------
    def set_limit(self, limit: int) -> dict:
        """Change the cap; returns once live handles are within the new cap.

        When lowering, permits are revoked newest-first until ``in_use`` no
        longer exceeds the limit.  Revocation closes the file right away; it
        does not wait for in-flight HTTP responses (a paused response holds no
        permit at all, and an active reader re-opens on demand).
        """
        limit = _validate_limit(limit)
        revoked: list[BodyReadPermit] = []
        with self._cond:
            self._limit = limit
            while len(self._permits) > limit:
                # Newest permit first: the most recently started read is the
                # most likely not to have prefetched anything yet.
                permit_id = next(reversed(self._permits))
                permit = self._permits.pop(permit_id)
                self._detach_locked(permit)
                permit._revoke()
                revoked.append(permit)
            self._total_revocations += len(revoked)
            self._cond.notify_all()
        return self.snapshot()

    def invalidate_body(self, body_id: str) -> int:
        """Revoke every permit open on ``body_id`` (the body was reclaimed)."""
        with self._cond:
            permits = self._by_body.pop(body_id, [])
            live = [p for p in permits if id(p) in self._permits]
            for permit in live:
                self._permits.pop(id(permit), None)
                permit._revoke()
            self._total_revocations += len(live)
            if live:
                self._cond.notify_all()
        return len(live)

    # -- reader ----------------------------------------------------------
    def acquire(self, body_id: str, path: str) -> BodyReadPermit:
        """Reserve a slot, open ``path`` and return the attached permit.

        Blocks while the cap is reached.  Raises the underlying ``OSError``
        from ``open`` (after returning the slot).
        """
        with self._cond:
            while len(self._permits) >= self._limit:
                self._cond.wait()
            permit = BodyReadPermit(self, body_id)
            self._permits[id(permit)] = permit
            self._by_body.setdefault(body_id, []).append(permit)
            self._total_opens += 1
        try:
            fh = open(path, "rb")
        except BaseException:
            permit.release()
            raise
        try:
            permit._attach(fh)
        except BaseException:
            permit.release()
            raise
        return permit

    # -- internals -------------------------------------------------------
    def _detach_locked(self, permit: BodyReadPermit) -> None:
        bucket = self._by_body.get(permit.body_id)
        if bucket is not None:
            try:
                bucket.remove(permit)
            except ValueError:
                pass
            if not bucket:
                self._by_body.pop(permit.body_id, None)

    def _release(self, permit: BodyReadPermit) -> None:
        with self._cond:
            if self._permits.pop(id(permit), None) is not None:
                self._detach_locked(permit)
                self._cond.notify_all()


class BudgetedReader:
    """Sequential reader over one body file that respects the budget.

    At most :data:`MAX_PREFETCH` bytes are fetched per permit acquisition;
    fetched bytes live in memory only.  ``seek`` accepts an absolute offset in
    the body.  Revoked reads are retried transparently by re-acquiring a
    permit, so a limit change in the middle of a stream does not lose bytes.
    """

    def __init__(
        self,
        budget: HandleBudget,
        path: str,
        body_id: str,
        *,
        size: int | None = None,
        max_prefetch: int = MAX_PREFETCH,
        on_open: Callable[[str], None] | None = None,
    ) -> None:
        if max_prefetch <= 0 or max_prefetch > MAX_PREFETCH:
            raise ValueError(
                f"预读上限必须在 1..{MAX_PREFETCH} 字节之间"
            )
        if size is not None and size < 0:
            raise ValueError("body size must be non-negative")
        self._budget = budget
        self._path = path
        self.body_id = body_id
        self._size = size
        self._max_prefetch = max_prefetch
        self._on_open = on_open
        self._pos = 0
        self._buf = b""
        self._buf_start = 0
        self.open_events = 0

    @property
    def position(self) -> int:
        return self._pos

    @property
    def buffered(self) -> int:
        return len(self._buf)

    def seek(self, offset: int) -> None:
        if offset < 0:
            raise ValueError("offset must be non-negative")
        self._pos = offset
        if not (self._buf_start <= offset <= self._buf_start + len(self._buf)):
            self._buf = b""

    def read(self, size: int) -> bytes:
        """Return at most ``size`` bytes; ``b""`` means end of file."""
        if size <= 0:
            return b""
        out = bytearray()
        while len(out) < size:
            if not self._buf:
                self._fill()
                if not self._buf:
                    break
            take = min(size - len(out), len(self._buf))
            out += self._buf[:take]
            self._buf = self._buf[take:]
            self._buf_start += take
            self._pos += take
        return bytes(out)

    def _fill(self) -> None:
        if self._size is not None and self._pos >= self._size:
            self._buf = b""
            return
        while True:
            permit = self._budget.acquire(self.body_id, self._path)
            try:
                permit.seek(self._pos)
                want = self._max_prefetch
                if self._size is not None:
                    want = min(want, self._size - self._pos)
                data = permit.read(want)
            except PermitRevoked:
                continue
            finally:
                permit.release()
            # The handle is closed here, before the caller can pause.  Only
            # the in-memory buffer lives on.
            self.open_events += 1
            if self._on_open is not None:
                self._on_open(self.body_id)
            self._buf = data
            self._buf_start = self._pos
            return


def _validate_limit(limit: int) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("句柄上限必须是整数")
    if not (MIN_HANDLE_LIMIT <= limit <= MAX_HANDLE_LIMIT):
        raise ValueError(
            f"句柄上限必须在 {MIN_HANDLE_LIMIT}..{MAX_HANDLE_LIMIT} 之间"
        )
    return limit

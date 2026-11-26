"""HTTP range serving over a pinned release.

Reads go through :class:`artifact_repo.budget.BudgetedReader`, so this module
never holds a body-file handle across a ``yield``.  A response that is paused
by a slow client owns a small in-memory prefetch buffer (at most 1 MiB) and no
file handle, which is what lets an operator lower the process-wide handle cap
while a download is stalled.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterator

from .budget import BudgetedReader
from .store import Release, Repo

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
STREAM_CHUNK = 64 * 1024


@dataclass
class RangeSpec:
    start: int
    end: int  # inclusive

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def content_range(self, total: int) -> str:
        return f"bytes {self.start}-{self.end}/{total}"


@dataclass
class ServeStats:
    release_id: int = 0
    start: int = 0
    length: int = 0
    planned_opens: int = 0
    body_files_opened: int = 0
    body_opens: int = 0
    bytes_sent: int = 0
    opened_body_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "release_id": self.release_id,
            "start": self.start,
            "length": self.length,
            "planned_opens": self.planned_opens,
            "body_files_opened": self.body_files_opened,
            "body_opens": self.body_opens,
            "bytes_sent": self.bytes_sent,
            "opened_body_ids": list(self.opened_body_ids),
        }


class UnsatisfiableRange(Exception):
    pass


def parse_range_header(header: str | None, total: int) -> RangeSpec | None:
    """Parse a single-range ``Range`` header.

    Returns ``None`` when the header is absent, malformed or holds several
    ranges: RFC 9110 lets a server ignore bad range *syntax* and serve the
    full representation.  A syntactically valid range outside the
    representation raises :class:`UnsatisfiableRange` (HTTP 416).
    """
    if not header:
        return None
    header = header.strip()
    if "," in header:
        return None
    match = RANGE_RE.match(header)
    if not match:
        return None
    raw_start, raw_end = match.groups()
    if raw_start == "" and raw_end == "":
        return None
    if raw_start == "":
        suffix = int(raw_end)
        if suffix == 0 or total == 0:
            raise UnsatisfiableRange()
        return RangeSpec(max(total - suffix, 0), total - 1)
    start = int(raw_start)
    if raw_end == "":
        end = total - 1
    else:
        end = int(raw_end)
        if end < start:
            raise UnsatisfiableRange()
    if start >= total:
        raise UnsatisfiableRange()
    return RangeSpec(start, min(end, total - 1))


def intersecting_segments(release: Release, start: int, length: int):
    end = start + length
    return [
        seg
        for seg in release.segments
        if seg.offset < end and seg.offset + seg.size > start
    ]


def plan_open_count(release: Release, start: int, length: int) -> int:
    """Distinct body files a request for this range must open."""
    return len({seg.body_id for seg in intersecting_segments(release, start, length)})


def _budgeted_path(repo: Repo, body_id: str) -> str:
    # Cache-friendly and does not itself hold a handle.
    return repo.body_path_for(body_id)


def iter_product_bytes(
    repo: Repo, release: Release, start: int, length: int, stats: ServeStats
) -> Iterator[bytes]:
    """Yield the requested product bytes through the shared handle budget.

    Handles are acquired only while a body is actually being read.  After at
    most :data:`artifact_repo.budget.MAX_PREFETCH` bytes the handle is closed
    and the bytes are yielded from memory, so a client that stops reading does
    not pin a body-file handle.
    """
    hits = intersecting_segments(release, start, length)
    range_end = start + length
    budget = repo.budget

    per_body: dict[str, int] = {}

    def note_open(body_id: str) -> None:
        per_body[body_id] = per_body.get(body_id, 0) + 1
        stats.body_opens += 1
        # Publish incrementally so a response interrupted mid-stream still
        # reports how many bodies it opened before it stopped.
        stats.body_files_opened = len(per_body)
        stats.opened_body_ids = list(per_body)

    served = 0
    for seg in hits:
        seg_start = max(start, seg.offset)
        seg_stop = min(range_end, seg.offset + seg.size)
        take = seg_stop - seg_start
        if take <= 0:
            continue
        path = _budgeted_path(repo, seg.body_id)
        reader = BudgetedReader(
            budget, path, seg.body_id, size=seg.size, on_open=note_open
        )
        reader.seek(seg_start - seg.offset)
        left = take
        while left > 0:
            block = reader.read(min(STREAM_CHUNK, left))
            if not block:
                raise OSError(f"正文 {seg.body_id} 在区间内提前结束")
            stats.bytes_sent += len(block)
            served += len(block)
            left -= len(block)
            yield block

    if served != length:
        raise OSError("发布清单覆盖的字节数少于请求区间")


def digest_range(repo: Repo, release: Release, start: int, length: int) -> str:
    stats = ServeStats()
    h = hashlib.sha256()
    for block in iter_product_bytes(repo, release, start, length, stats):
        h.update(block)
    return h.hexdigest()

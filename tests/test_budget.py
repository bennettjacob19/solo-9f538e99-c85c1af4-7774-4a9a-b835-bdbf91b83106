"""Process-wide body-read handle budget: cap, live reconfiguration, prefetch.

These tests exercise the real streaming path (``iter_product_bytes``) with a
shared :class:`~artifact_repo.budget.HandleBudget`, including the operator
scenario: one download pauses mid-body, the limit drops to 1, and another
Range request plus a publish must still complete; the paused reader then
finishes reading its original (pinned) product.
"""

import hashlib
import io
import os
import tempfile
import threading
import time
import unittest

from artifact_repo.budget import (
    MAX_PREFETCH,
    BudgetedReader,
    HandleBudget,
    PermitRevoked,
)
from artifact_repo.serving import ServeStats, iter_product_bytes
from artifact_repo.store import Repo

MIB = 1024 * 1024


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TempRepo:
    """Small helper: a repo with numbered shards and one published release."""

    def __init__(self, parts, hot="", max_write=0, handle_limit=32):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repo(self.tmp.name, handle_limit=handle_limit)
        for n, p in enumerate(parts, 1):
            self.repo.store_shard(n, io.BytesIO(p))
        manifest = "\n".join(f"{n} {sha(p)}" for n, p in enumerate(parts, 1))
        self.result = self.repo.publish(
            manifest_text=manifest, hot_ranges_text=hot, max_write=max_write
        )
        self.release = self.result.release
        self.product = b"".join(parts)

    def close(self):
        self.tmp.cleanup()


class HandleBudgetUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "body.bin")
        with open(self.path, "wb") as fh:
            fh.write(b"0123456789" * 1000)

    def tearDown(self):
        self.tmp.cleanup()

    def test_cap_is_never_exceeded(self):
        budget = HandleBudget(2)
        permits = [budget.acquire("b", self.path) for _ in range(2)]
        self.assertEqual(budget.in_use, 2)
        got = []
        t = threading.Thread(target=lambda: got.append(budget.acquire("b", self.path)))
        t.start()
        time.sleep(0.15)
        self.assertEqual(got, [], "third acquire must block at the cap")
        permits[0].release()
        t.join(timeout=2)
        self.assertEqual(len(got), 1)
        got[0].release()
        for p in permits[1:]:
            p.release()
        self.assertEqual(budget.in_use, 0)

    def test_lower_limit_revokes_immediately(self):
        budget = HandleBudget(4)
        permits = [budget.acquire("b", self.path) for _ in range(4)]
        self.assertEqual(budget.in_use, 4)
        snapshot = budget.set_limit(1)
        # set_limit only returns once handles are actually gone.
        self.assertEqual(snapshot["in_use"], 1)
        self.assertEqual(budget.in_use, 1)
        revoked = [p for p in permits if p.revoked]
        self.assertEqual(len(revoked), 3)
        for p in permits:
            if not p.revoked:
                p.release()
        self.assertEqual(budget.in_use, 0)

    def test_revoked_permit_read_raises(self):
        budget = HandleBudget(2)
        p1 = budget.acquire("b", self.path)
        p2 = budget.acquire("b", self.path)
        # Newest-first revocation: p2 is revoked, p1 survives.
        budget.set_limit(1)
        self.assertFalse(p1.revoked)
        self.assertTrue(p2.revoked)
        with self.assertRaises(PermitRevoked):
            p2.read(1)
        p1.release()
        p2.release()  # idempotent after revocation
        self.assertEqual(budget.in_use, 0)

    def test_invalidate_body_revokes_and_frees_slot(self):
        budget = HandleBudget(2)
        a = budget.acquire("body-a", self.path)
        b = budget.acquire("body-b", self.path)
        self.assertEqual(budget.in_use, 2)
        n = budget.invalidate_body("body-a")
        self.assertEqual(n, 1)
        self.assertTrue(a.revoked)
        self.assertFalse(b.revoked)
        self.assertEqual(budget.in_use, 1)
        # A fresh acquire now fits.
        c = budget.acquire("body-c", self.path)
        c.release()
        b.release()


class BudgetedReaderUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "body.bin")
        self.data = os.urandom(3 * MIB + 12345)
        with open(self.path, "wb") as fh:
            fh.write(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prefetch_is_capped_and_matches_bytes(self):
        budget = HandleBudget(4)
        reader = BudgetedReader(budget, self.path, "x")
        out = bytearray()
        while True:
            block = reader.read(100_000)
            if not block:
                break
            out += block
        self.assertEqual(bytes(out), self.data)
        # Reading in 100 KiB steps never asks for more than MAX_PREFETCH, and
        # handles are released between refills.
        self.assertEqual(budget.in_use, 0)
        self.assertGreaterEqual(reader.open_events, len(self.data) // MAX_PREFETCH)

    def test_seek_into_buffer(self):
        budget = HandleBudget(1)
        reader = BudgetedReader(budget, self.path, "x")
        first = reader.read(1000)
        self.assertEqual(first, self.data[:1000])
        reader.seek(500)
        self.assertEqual(reader.read(100), self.data[500:600])

    def test_prefetch_three_mib_uses_only_memory_not_disk(self):
        before = set(os.listdir(self.tmp.name))
        budget = HandleBudget(1)
        reader = BudgetedReader(budget, self.path, "x")
        reader.read(MIB)
        # Only the body file exists; no spill/temp file was created.
        after = set(os.listdir(self.tmp.name))
        self.assertEqual(before, after, "prefetch must not spill to disk")
        self.assertLessEqual(reader.buffered, MAX_PREFETCH)


class ServingScenario(unittest.TestCase):
    def test_eight_mib_download_opens_same_body_at_most_eight_times(self):
        data = os.urandom(8 * MIB)
        env = TempRepo([data], handle_limit=8)
        try:
            release = env.release
            self.assertEqual(len(release.segments), 1)
            body_id = release.segments[0].body_id
            stats = ServeStats()
            budget = env.repo.budget
            opens_before = budget.snapshot()["total_opens"]
            out = bytearray()
            for block in iter_product_bytes(
                env.repo, release, 0, len(data), stats
            ):
                out += block
            self.assertEqual(bytes(out), data)
            opens = budget.snapshot()["total_opens"] - opens_before
            # 8 MiB at 1 MiB prefetch => 8 opens, never more.
            self.assertLessEqual(opens, 8)
            self.assertEqual(stats.body_files_opened, 1)
            self.assertEqual(stats.opened_body_ids, [body_id])
            self.assertEqual(stats.bytes_sent, len(data))
        finally:
            env.close()

    def test_paused_reader_releases_handle(self):
        data = os.urandom(4 * MIB)
        env = TempRepo([data], handle_limit=8)
        try:
            release = env.release
            stats = ServeStats()
            stream = iter_product_bytes(env.repo, release, 0, len(data), stats)
            next(stream)  # one chunk, then "client stops reading"
            # Paused: the handle was closed and the slot returned.
            self.assertEqual(env.repo.budget.in_use, 0)
        finally:
            env.close()

    def test_lower_to_one_while_paused_then_other_range_and_publish_work(self):
        """The operator drill from the requirements."""
        data = os.urandom(3 * MIB)
        env = TempRepo([data], handle_limit=8)
        try:
            repo = env.repo
            # A real download pins the release at request start.
            release = repo.pin_active_release()
            stats = ServeStats()
            paused = iter_product_bytes(repo, release, 0, len(data), stats)
            head = next(paused)
            self.assertTrue(data.startswith(head))

            # Lower the cap while the download is paused at 1 MiB (one chunk).
            snapshot = repo.set_handle_limit(1)
            self.assertEqual(snapshot["limit"], 1)
            self.assertLessEqual(snapshot["in_use"], 1)

            # Another Range request completes under limit 1...
            other = ServeStats()
            mid = len(data) // 2
            got = b"".join(
                iter_product_bytes(repo, release, mid, 4096, other)
            )
            self.assertEqual(got, data[mid : mid + 4096])

            # ...and a publish still completes.
            new_data = b"Z" * (3 * MIB)
            repo.store_shard(1, io.BytesIO(new_data))
            published = repo.publish(
                manifest_text=f"1 {sha(new_data)}",
                hot_ranges_text="",
                max_write=0,
            )
            self.assertEqual(published.release.total_size, len(new_data))

            # The paused reader resumes and finishes its original product.
            rest = b"".join(paused)
            self.assertEqual(head + rest, data)
            repo.release_pin(release.id)
        finally:
            env.close()

    def test_broken_connection_returns_quota(self):
        data = os.urandom(4 * MIB)
        env = TempRepo([data], handle_limit=8)
        try:
            release = env.release
            stats = ServeStats()
            stream = iter_product_bytes(env.repo, release, 0, len(data), stats)
            next(stream)
            stream.close()  # simulates a dropped connection
            self.assertEqual(env.repo.budget.in_use, 0)
            # Full quota is available again.
            self.assertEqual(env.repo.budget.snapshot()["in_use"], 0)
        finally:
            env.close()

    def test_reclaimed_body_does_not_hold_a_slot(self):
        """A body freed by GC takes its handle (and quota) with it."""
        data = os.urandom(2 * MIB)
        env = TempRepo([data], handle_limit=4)
        try:
            repo = env.repo
            release = repo.pin_active_release()
            body_id = release.segments[0].body_id
            path = repo.body_path_for(body_id)
            permit = repo.budget.acquire(body_id, path)
            self.assertEqual(repo.budget.in_use, 1)
            # Publish a different product, then GC the retired body.
            new = b"Q" * (2 * MIB)
            repo.store_shard(1, io.BytesIO(new))
            repo.publish(
                manifest_text=f"1 {sha(new)}", hot_ranges_text="", max_write=0
            )
            repo.release_pin(release.id)
            repo.gc()
            self.assertTrue(permit.revoked)
            self.assertEqual(repo.budget.in_use, 0)
            with self.assertRaises(PermitRevoked):
                permit.read(1)
            self.assertFalse(os.path.exists(path))
        finally:
            env.close()

    def test_many_concurrent_readers_respect_the_cap(self):
        data = os.urandom(3 * MIB)
        env = TempRepo([data], handle_limit=2)
        try:
            release = env.release
            peak = [0]
            errors = []

            def worker():
                try:
                    st = ServeStats()
                    got = b"".join(
                        iter_product_bytes(env.repo, release, 0, len(data), st)
                    )
                    assert got == data
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5
            while any(t.is_alive() for t in threads) and time.monotonic() < deadline:
                peak[0] = max(peak[0], env.repo.budget.in_use)
                time.sleep(0.005)
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errors, [])
            self.assertLessEqual(peak[0], 2, "cap must never be exceeded")
            self.assertEqual(env.repo.budget.in_use, 0)
        finally:
            env.close()


class PublishUsesSharedBudget(unittest.TestCase):
    def test_publish_reads_run_under_the_cap_and_release_everything(self):
        # A merge publish reads both shard bodies for verification, writes the
        # merged body, then re-reads the product.  All of those reads flow
        # through the shared cap and must return every slot afterwards.
        parts = [os.urandom(2 * MIB), os.urandom(2 * MIB)]
        tmp = tempfile.TemporaryDirectory()
        try:
            repo = Repo(tmp.name, handle_limit=4)
            for n, p in enumerate(parts, 1):
                repo.store_shard(n, io.BytesIO(p))
            opens_before = repo.budget.total_opens
            result = repo.publish(
                manifest_text="\n".join(f"{n} {sha(p)}" for n, p in enumerate(parts, 1)),
                hot_ranges_text=f"0 {4 * MIB} 1",
                max_write=4 * MIB,
            )
            self.assertGreater(result.release.new_write_bytes, 0)
            self.assertGreater(repo.budget.total_opens, opens_before)
            self.assertEqual(repo.budget.in_use, 0)
            # Verification reads did not spill to disk.
            self.assertEqual(
                [n for n in os.listdir(os.path.join(tmp.name, "tmp"))], []
            )
        finally:
            tmp.cleanup()


class WebHandleLimit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repo(self.tmp.name, handle_limit=8)
        data = os.urandom(64 * 1024)
        self.repo.store_shard(1, io.BytesIO(data))
        self.repo.publish(
            manifest_text=f"1 {sha(data)}", hot_ranges_text="", max_write=0
        )
        from artifact_repo.web import create_app

        self.app = create_app(self.repo)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_shows_limit_and_usage(self):
        body = self.client.get("/").get_data(as_text=True)
        self.assertIn('id="handle-limit">8<', body)
        self.assertIn('id="handle-inuse">0<', body)

    def test_post_handles_changes_limit(self):
        resp = self.client.post("/handles", data={"limit": "2"}, follow_redirects=True)
        self.assertEqual(self.repo.budget.limit, 2)
        self.assertIn("句柄上限已改为 2", resp.get_data(as_text=True))

    def test_post_handles_rejects_out_of_range(self):
        resp = self.client.post("/handles", data={"limit": "0"}, follow_redirects=True)
        self.assertEqual(self.repo.budget.limit, 8)
        self.assertIn("必须在", resp.get_data(as_text=True))

    def test_api_handles_get_and_post(self):
        self.assertEqual(self.client.get("/api/handles").get_json()["limit"], 8)
        resp = self.client.post("/api/handles", json={"limit": 3})
        self.assertEqual(resp.get_json()["limit"], 3)
        self.assertEqual(self.client.get("/api/state").get_json()["handles"]["limit"], 3)

    def test_verify_reports_response_body_opens(self):
        resp = self.client.get("/verify?start=0&length=1024")
        body = resp.get_data(as_text=True)
        self.assertIn('id="bodyopens">', body)
        self.assertIn('id="budgetopens">', body)
        # The trial range is 1024 bytes, all from one body, so the response
        # opened that body exactly once.
        self.assertIn('id="bodyopens">1<', body)

    def test_head_and_416_hold_no_handles(self):
        self.client.head("/artifact/current", headers={"Range": "bytes=0-99"})
        self.assertEqual(self.repo.budget.in_use, 0)
        resp = self.client.get("/artifact/current", headers={"Range": "bytes=99999999-"})
        self.assertEqual(resp.status_code, 416)
        self.assertEqual(self.repo.budget.in_use, 0)

    def test_shard_download_uses_budget_and_releases(self):
        body = self.client.get("/shards/1").get_data()
        self.assertEqual(len(body), 64 * 1024)
        self.assertEqual(self.repo.budget.in_use, 0)


class RealHttpHandleLimit(unittest.TestCase):
    """Drive the real server: pause one response, drop the cap, keep serving."""

    def setUp(self):
        import socket
        import threading

        from werkzeug.serving import make_server

        self.data = os.urandom(4 * MIB)
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repo(self.tmp.name, handle_limit=8)
        self.repo.store_shard(1, io.BytesIO(self.data))
        self.repo.publish(
            manifest_text=f"1 {sha(self.data)}", hot_ranges_text="", max_write=0
        )
        from artifact_repo.web import create_app

        self.app = create_app(self.repo)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = make_server("127.0.0.1", self.port, self.app, threaded=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def _slow_get(self):
        import socket

        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.settimeout(30)
        sock.connect(("127.0.0.1", self.port))
        sock.sendall(
            b"GET /artifact/current HTTP/1.1\r\nHost: x\r\n"
            b"Range: bytes=0-" + str(len(self.data) - 1).encode() + b"\r\n\r\n"
        )
        return sock

    def test_pause_then_lower_limit_to_one_other_requests_still_work(self):
        import http.client
        import time

        sock = self._slow_get()
        first = sock.recv(8192)
        time.sleep(0.5)
        self.assertIn(b"206", first.split(b"\r\n", 1)[0])

        # While the first response is stalled, drop the cap to 1.  It returns
        # promptly: the paused response holds no handle.
        started = time.monotonic()
        snapshot = self.repo.set_handle_limit(1)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(snapshot["limit"], 1)
        self.assertLessEqual(snapshot["in_use"], 1)

        # A different Range request completes under the new cap.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(
            "GET", "/artifact/current", headers={"Range": "bytes=100-1099"}
        )
        resp = conn.getresponse()
        chunk = resp.read()
        conn.close()
        self.assertEqual(resp.status, 206)
        self.assertEqual(chunk, self.data[100:1100])

        # Drain the stalled response: it must be the complete original body.
        received = first[first.index(b"\r\n\r\n") + 4 :]
        sock.settimeout(60)
        while len(received) < len(self.data):
            more = sock.recv(1 << 16)
            if not more:
                break
            received += more
        sock.close()
        self.assertEqual(received, self.data)
        self.assertEqual(self.repo.budget.in_use, 0)
        self.assertEqual(self.repo.budget.limit, 1)


if __name__ == "__main__":
    unittest.main()

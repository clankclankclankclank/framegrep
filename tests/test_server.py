import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from framegrep import db, server
from framegrep.search import Index


class MediaTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        home = Path(directory.name)
        patcher = patch.object(db, "HOME", home)
        patcher.start()
        self.addCleanup(patcher.stop)
        conn = self.conn = db.connect()
        self.addCleanup(conn.close)
        self.path = home / "test.mp4"
        self.path.write_bytes(b"0123456789")
        conn.execute("INSERT INTO videos(id,path,status) VALUES(1,?,'done')", (str(self.path),))
        conn.commit()
        self.index = Index(conn)
        self.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(conn, self.index))
        self.addCleanup(self.http.server_close)
        thread = threading.Thread(target=self.http.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.http.shutdown)

    def request(self, path="/video/1", method="GET", **headers):
        client = HTTPConnection(*self.http.server_address, timeout=3)
        try:
            client.request(method, path, headers=headers)
            r = client.getresponse()
            return r.status, r.headers, r.read()
        finally:
            client.close()

    def test_head(self):
        code, headers, body = self.request(method="HEAD", Range="bytes=2-5")
        self.assertEqual((code, headers["Content-Length"], body), (200, "10", b""))
        self.assertEqual(self.request("/api/stats", "HEAD")[2], b"")

    def test_missing_or_empty_video(self):
        self.path.write_bytes(b"")
        self.assertEqual(self.request()[2], b"")
        self.assertEqual(self.request(Range="bytes=0-")[0], 416)
        self.path.unlink()
        self.assertEqual(self.request()[0], 404)

    def test_ranges(self):
        for value, body in [("bytes=-3", b"789"), ("bytes=8-20", b"89"), ("Bytes=0-2", b"012")]:
            code, headers, result = self.request(Range=value)
            self.assertEqual((code, result), (206, body))
            self.assertEqual(int(headers["Content-Length"]), len(body))
        for value in ["bytes=10-", "bytes=3-2", "bytes=-0", "bytes=" + "9" * 5000 + "-"]:
            code, headers, _ = self.request(Range=value)
            self.assertEqual((code, headers["Content-Range"]), (416, "bytes */10"))

    def test_thumbnail_visibility(self):
        for vid in (1, 2):
            (db.thumb_dir(vid) / "000001.jpg").write_bytes(b"thumb")
        self.assertEqual(self.request("/thumb/1/1")[2], b"thumb")
        self.assertEqual(self.request("/thumb/2/1")[0], 404)
        self.assertEqual(self.request("/thumb/1/2")[0], 404)
        self.assertEqual(self.request("/video/" + "1" * 5000)[0], 404)

    def test_stats_ignore_pending_transcripts(self):
        self.conn.execute("INSERT INTO videos(id,path) VALUES(2,'pending')")
        self.conn.executemany("INSERT INTO lines(video_id,text) VALUES(?,?)", [(1, "one"), (2, "two")])
        self.conn.commit()
        self.assertEqual(json.loads(self.request("/api/stats")[2]), {"videos": 1, "lines": 1, "frames": 0})

    def test_query_budget(self):
        for query in ("q=" + "a" * 2049, "x=1&" * 40):
            self.assertEqual(self.request("/api/search?" + query)[0], 400)
        self.assertEqual(self.request("/api/search?q=%20")[2], b"[]")

    def test_many_repeated_search_terms(self):
        self.assertEqual(self.index._speech("word " * 10000, 10), [])

    def test_top_k_matches_stable_full_sort(self):
        import numpy as np
        scores = np.random.default_rng(7).integers(0, 8, 4096).astype("float32")
        self.index.mat = scores[:, None]
        with patch("framegrep.models.embed_text", return_value=np.ones(1)):
            for k in (1, 200, len(scores)):
                actual = [i for i, _ in self.index._visual("test", k)]
                self.assertEqual(actual, np.argsort(-scores, kind="stable")[:k].tolist())

    def test_speech_thumbnail_uses_actual_sampling_rate(self):
        self.index.samples = {1: [(0, 1), (2, 2), (4, 3)]}
        with patch.object(self.index, "_speech", return_value=[(1, 3.8, 5, "hello", 0)]):
            self.assertEqual(self.index.search("hello")[0]["n"], 3)
        self.assertEqual(self.index._nearest_frame(1, 100), 3)

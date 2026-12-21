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

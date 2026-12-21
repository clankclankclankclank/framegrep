import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from framegrep import db, indexer


class IndexingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        home = Path(directory.name)
        patcher = patch.object(db, "HOME", home)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.conn = db.connect()
        self.addCleanup(self.conn.close)
        self.path = home / "clip.mp4"
        self.path.touch()

    def test_failed_probe_preserves_previous_index(self):
        self.conn.execute("INSERT INTO videos(id,path,status) VALUES(1,?,'done')", (str(self.path),))
        self.conn.commit()
        thumb = db.thumb_dir(1) / "000001.jpg"
        thumb.write_bytes(b"old")
        with patch.object(indexer, "probe", return_value=(1, True, False)):
            self.assertIsNone(indexer.index_video(self.conn, self.path, log=lambda _: None))
        self.assertEqual(thumb.read_bytes(), b"old")
        self.assertEqual(self.conn.execute("SELECT status FROM videos").fetchone(), ("done",))
        self.assertFalse(self.conn.in_transaction)

    def test_scan_follows_file_aliases_once(self):
        (self.path.parent / "alias.mp4").symlink_to(self.path)
        self.assertEqual(indexer.scan(self.path.parent), [self.path.resolve()])

    def test_unknown_duration_keeps_video_stream(self):
        with patch.object(indexer.subprocess, "run") as run:
            run.return_value.stdout = '{"format":{"duration":"N/A"},"streams":[{"codec_type":"video"}]}'
            self.assertEqual(indexer.probe(self.path), (0, False, True))
            self.assertEqual(run.call_args.kwargs["timeout"], 60)

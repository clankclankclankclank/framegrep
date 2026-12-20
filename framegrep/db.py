"""SQLite store: videos, sampled frames (with CLIP vectors) and transcript lines (FTS5)."""
import sqlite3, os
from pathlib import Path

HOME = Path(os.environ.get("FRAMEGREP_HOME", Path.home() / ".framegrep"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, mtime REAL,
  duration REAL, status TEXT DEFAULT 'pending');
CREATE TABLE IF NOT EXISTS frames(
  id INTEGER PRIMARY KEY, video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
  t REAL, n INTEGER, vec BLOB);
CREATE INDEX IF NOT EXISTS frames_video ON frames(video_id);
CREATE TABLE IF NOT EXISTS lines(
  id INTEGER PRIMARY KEY, video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
  t0 REAL, t1 REAL, text TEXT);
CREATE INDEX IF NOT EXISTS lines_video_time ON lines(video_id,t0,t1);
CREATE VIRTUAL TABLE IF NOT EXISTS lines_fts USING fts5(text, content='lines', content_rowid='id');
"""

def connect():
    HOME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HOME / "index.db", check_same_thread=False)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    # External-content FTS must track cascaded deletes as well as inserts.
    db.executescript("""
    CREATE TRIGGER IF NOT EXISTS lines_delete AFTER DELETE ON lines BEGIN
      INSERT INTO lines_fts(lines_fts,rowid,text) VALUES (\'delete\',old.id,old.text);
    END;
    """)
    return db

def thumb_dir(video_id):
    d = HOME / "thumbs" / str(video_id)
    d.mkdir(parents=True, exist_ok=True)
    return d

import numpy as np
from framegrep import db as dbm, search

def make(tmp_path, monkeypatch):
    monkeypatch.setattr(dbm, "HOME", tmp_path)
    conn = dbm.connect()
    vid = conn.execute("INSERT INTO videos(path,size,mtime,duration,status) VALUES('a.mp4',1,1,30,'done')").lastrowid
    vecs = np.eye(512, dtype="float32")[:30]
    for t in range(30):
        conn.execute("INSERT INTO frames(video_id,t,n,vec) VALUES(?,?,?,?)", (vid, float(t), t + 1, vecs[t].tobytes()))
    lid = conn.execute("INSERT INTO lines(video_id,t0,t1,text) VALUES(?,?,?,?)", (vid, 20.0, 24.0, "fixing the memory leak")).lastrowid
    conn.execute("INSERT INTO lines_fts(rowid,text) VALUES(?,?)", (lid, "fixing the memory leak"))
    conn.commit()
    return conn

def test_visual_ranks_matching_frame_first(tmp_path, monkeypatch):
    conn = make(tmp_path, monkeypatch)
    monkeypatch.setattr(search.models, "embed_text", lambda q: np.eye(512, dtype="float32")[7])
    res = search.Index(conn).search("zzz")
    assert res[0]["t"] == 7.0 and res[0]["visual"] is not None

def test_speech_hit_found_by_keyword(tmp_path, monkeypatch):
    conn = make(tmp_path, monkeypatch)
    monkeypatch.setattr(search.models, "embed_text", lambda q: np.zeros(512, dtype="float32"))
    res = search.Index(conn).search("memory leak")
    assert any(r["speech"] and abs(r["t"] - 20.0) < 4 for r in res)

def test_hybrid_boosts_agreeing_hit(tmp_path, monkeypatch):
    conn = make(tmp_path, monkeypatch)
    monkeypatch.setattr(search.models, "embed_text", lambda q: np.eye(512, dtype="float32")[20])
    res = search.Index(conn).search("memory leak")
    assert res[0]["speech"] and res[0]["visual"] is not None  # seen AND said ranks first

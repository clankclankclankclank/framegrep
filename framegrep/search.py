"""Hybrid search: CLIP cosine over frames + FTS5 BM25 over transcript, fused with reciprocal rank fusion."""
import re
from bisect import bisect_left
import numpy as np
from . import models

class Index:
    def __init__(self, conn):
        self.conn = conn
        self.reload()

    def reload(self):
        rows = self.conn.execute("SELECT f.id,f.video_id,f.t,f.n,f.vec FROM frames f JOIN videos v ON v.id=f.video_id WHERE v.status='done' ORDER BY f.id").fetchall()
        self.meta = [(r[1], r[2], r[3]) for r in rows]
        self.samples = {}
        for vid, timestamp, number in self.meta:
            self.samples.setdefault(vid, []).append((timestamp, number))
        for samples in self.samples.values():
            samples.sort()
        self.mat = np.frombuffer(b"".join(r[4] for r in rows), dtype="float32").reshape(len(rows), -1) if rows else np.zeros((0, 512), "float32")
        self.videos = {r[0]: {"id": r[0], "path": r[1], "duration": r[2]}
                       for r in self.conn.execute("SELECT id,path,duration FROM videos WHERE status='done'")}

    def _nearest_frame(self, vid, timestamp):
        samples = self.samples.get(vid)
        if not samples:
            return int(timestamp) + 1
        pos = bisect_left(samples, (timestamp,))
        return min(samples[max(0, pos - 1):pos + 1], key=lambda s: abs(s[0] - timestamp))[1]

    def _visual(self, q, k):
        if not len(self.mat): return []
        sims = self.mat @ models.embed_text(q)
        if k <= 0:
            return []
        if len(sims) <= k:
            top = np.argsort(-sims, kind="stable")[:k]
        else:
            # Include the first frame IDs at the cutoff for deterministic ties.
            cutoff = np.partition(sims, len(sims) - k)[len(sims) - k]
            higher = np.flatnonzero(sims > cutoff)
            tied = np.flatnonzero(sims == cutoff)[:k - len(higher)]
            candidates = np.concatenate((higher, tied))
            top = candidates[np.argsort(-sims[candidates], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]

    def _speech(self, q, k):
        terms = re.findall(r"\w+", q.lower())
        if not terms: return []
        # Bound the FTS expression depth, preserving first occurrence order.
        unique = list(dict.fromkeys(terms))[:256]
        match = " OR ".join(f'"{t}"' for t in unique)
        rows = self.conn.execute(
            "SELECT l.video_id,l.t0,l.t1,l.text,bm25(lines_fts) FROM lines_fts JOIN lines l ON l.id=lines_fts.rowid JOIN videos v ON v.id=l.video_id "
            "WHERE lines_fts MATCH ? AND v.status='done' ORDER BY bm25(lines_fts), l.id LIMIT ?", (match, k)).fetchall()
        return rows

    def search(self, q, limit=24, pool=200, merge_within=4.0):
        """Reciprocal-rank-fuse visual and speech hits, merging hits that fall within a few seconds."""
        buckets = {}
        def bucket(vid, t):
            return buckets.setdefault((vid, int(t // merge_within)), {
                "video_id": vid, "t": t, "n": int(t) + 1, "score": 0.0, "vr": None, "sr": None,
                "visual": None, "text": None, "speech": False})
        for rank, (i, sim) in enumerate(self._visual(q, pool)):
            vid, t, n = self.meta[i]
            b = bucket(vid, t)
            if b["vr"] is None: b["vr"] = rank  # best (first) rank per bucket: a bucket never beats a better one by having more frames
            if b["visual"] is None or sim > b["visual"]:
                b["visual"], b["t"], b["n"] = sim, t, n
        for rank, (vid, t0, t1, text, _) in enumerate(self._speech(q, pool)):
            b = bucket(vid, t0)
            if b["sr"] is None:
                b["sr"] = rank
                b["speech"], b["text"] = True, text
                if b["visual"] is None: b["t"], b["n"] = t0, self._nearest_frame(vid, t0)
        for b in buckets.values():
            b["score"] = sum(1 / (60 + r) for r in (b["vr"], b["sr"]) if r is not None)
        out = sorted(buckets.values(), key=lambda c: -c["score"])[:limit]
        for c in out:
            c["video"] = self.videos.get(c["video_id"], {}).get("path", "?")
            if c["text"] is None:  # nearest transcript line for context
                r = self.conn.execute("SELECT text FROM lines WHERE video_id=? AND t0<=? AND t1>=? LIMIT 1",
                                      (c["video_id"], c["t"], c["t"])).fetchone()
                c["text"] = r[0] if r else None
        return out

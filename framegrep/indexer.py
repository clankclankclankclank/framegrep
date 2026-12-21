"""Resumable indexing: ffmpeg -> sampled frames -> CLIP vectors, plus Whisper transcript."""
import subprocess, json, shutil, sys, math
from pathlib import Path
from PIL import Image
from . import db as dbm, models

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=60)
    j = json.loads(out.stdout or "{}")
    kinds = {s["codec_type"] for s in j.get("streams", [])}
    try:
        duration = float(j.get("format", {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0
    return duration if math.isfinite(duration) and duration > 0 else 0, "audio" in kinds, "video" in kinds

def load_audio(path):
    """Decode to 16 kHz mono float32 with ffmpeg (avoids PyAV version issues)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="float32")

def scan(folder):
    p = Path(folder).expanduser()
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT)
    return list(dict.fromkeys(f.resolve() for f in files))

def index_video(conn, path, fps=1.0, whisper_size="base", log=print):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    st = path.stat()
    row = conn.execute("SELECT id,size,mtime,status FROM videos WHERE path=?", (str(path),)).fetchone()
    if row and row[1] == st.st_size and row[2] == st.st_mtime and row[3] == "done":
        log(f"skip   {path.name} (already indexed)"); return row[0]
    dur, has_audio, has_video = probe(path)
    if not has_video: log(f"skip   {path.name} (no video stream)"); return None
    if row:  # changed or interrupted: start clean
        conn.execute("DELETE FROM videos WHERE id=?", (row[0],)); shutil.rmtree(dbm.HOME / "thumbs" / str(row[0]), ignore_errors=True)
    vid = conn.execute("INSERT INTO videos(path,size,mtime,duration) VALUES(?,?,?,?)",
                       (str(path), st.st_size, st.st_mtime, dur)).lastrowid
    conn.commit()
    tdir = dbm.thumb_dir(vid)
    log(f"frames {path.name} ({dur:.0f}s)")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale=-2:224",
                    "-q:v", "4", str(tdir / "%06d.jpg")], check=True)
    files = sorted(tdir.glob("*.jpg"))
    B = 64
    for i in range(0, len(files), B):
        batch = files[i:i + B]
        images = []
        for f in batch:
            with Image.open(f) as image:
                images.append(image.convert("RGB"))
        vecs = models.embed_images(images)
        conn.executemany("INSERT INTO frames(video_id,t,n,vec) VALUES(?,?,?,?)",
                         [(vid, (i + k) / fps, i + k + 1, vecs[k].tobytes()) for k in range(len(batch))])
        print(f"\r  embedded {min(i + B, len(files))}/{len(files)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    if has_audio:
        log(f"speech {path.name}")
        segs, _ = models.whisper(whisper_size).transcribe(load_audio(path), vad_filter=True)
        for s in segs:
            text = s.text.strip()
            if not text: continue
            lid = conn.execute("INSERT INTO lines(video_id,t0,t1,text) VALUES(?,?,?,?)", (vid, s.start, s.end, text)).lastrowid
            conn.execute("INSERT INTO lines_fts(rowid,text) VALUES(?,?)", (lid, text))
    conn.execute("UPDATE videos SET status='done' WHERE id=?", (vid,))
    conn.commit()
    log(f"done   {path.name}")
    return vid

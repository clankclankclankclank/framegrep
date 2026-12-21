"""Local web UI: stdlib HTTP server, JSON search API, thumbnails and Range-capable video streaming."""
import json, mimetypes, os, re, stat
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from . import db as dbm
from .search import Index

WEB = Path(__file__).parent / "web"

def make_handler(conn, index):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items(): self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/": return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/search":
                try:
                    qs = parse_qs(u.query, max_num_fields=32)
                except ValueError:
                    return self._send(400, b"[]")
                q = (qs.get("q") or [""])[0].strip()
                if len(q) > 2048:
                    return self._send(400, b"[]")
                res = index.search(q) if q else []
                return self._send(200, json.dumps(res).encode())
            if u.path == "/api/stats":
                s = {"videos": len(index.videos), "frames": len(index.meta),
                     "lines": conn.execute(
                         "SELECT COUNT(*) FROM lines l JOIN videos v ON l.video_id=v.id WHERE v.status='done'"
                     ).fetchone()[0]}
                return self._send(200, json.dumps(s).encode())
            m = re.fullmatch(r"/thumb/([0-9]{1,19})/([0-9]{1,19})", u.path)
            if m and int(m[1]) in index.videos:
                f = dbm.HOME / "thumbs" / m[1] / f"{int(m[2]):06d}.jpg"
                try:
                    image = f.read_bytes()
                except OSError:
                    return self._send(404, b"thumbnail unavailable", "text/plain")
                return self._send(200, image, "image/jpeg", {"Cache-Control": "private, no-cache"})
            m = re.fullmatch(r"/video/([0-9]{1,19})", u.path)
            if m and int(m[1]) in index.videos: return self._video(index.videos[int(m[1])]["path"])
            self._send(404, b"not found", "text/plain")

        def _video(self, path):
            try:
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                stream = open(path, "rb")
            except OSError:
                return self._send(404, b"video unavailable", "text/plain")
            with stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    return self._send(404, b"video unavailable", "text/plain")
                return self._stream(path, stream, info.st_size)

        def _stream(self, path, f, size):
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and self.command != "HEAD":
                r = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", rng.strip(), re.I)
                if r and (r[1] or r[2]) and size:
                    if r[1]:
                        start = int(r[1])
                        if r[2]: end = min(int(r[2]), size - 1)
                    elif int(r[2]) > 0:
                        start = max(0, size - int(r[2]))
                    else:
                        start = size
                else:
                    start = size
                if start >= size or end < start:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
                code = 206
            else: code = 200
            self.send_response(code)
            self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "video/mp4")
            self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(end - start + 1))
            if code == 206: self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD": return
            try:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk: break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError): pass
    return H

def serve(conn, host="127.0.0.1", port=8420):
    srv = ThreadingHTTPServer((host, port), make_handler(conn, Index(conn)))
    print(f"framegrep UI on http://{host}:{port}  (Ctrl+C to stop)")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: srv.server_close()

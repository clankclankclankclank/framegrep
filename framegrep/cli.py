import argparse, json, math, shutil, sys
from contextlib import closing
from pathlib import Path
from . import db as dbm

def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return number

def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main(argv=None):
    ap = argparse.ArgumentParser(prog="framegrep", description="grep for your footage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="index a video or a folder of videos")
    a.add_argument("path"); a.add_argument("--fps", type=positive_float, default=1.0)
    a.add_argument("--whisper", default="base", help="tiny|base|small|medium")
    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument("query"); s.add_argument("-n", type=positive_int, default=10); s.add_argument("--json", action="store_true")
    v = sub.add_parser("serve", help="open the local web UI")
    v.add_argument("--port", type=int, default=8420)
    c = sub.add_parser("clip", help="cut a clip: framegrep clip VIDEO START END -o out.mp4")
    c.add_argument("video"); c.add_argument("start", type=float); c.add_argument("end", type=float); c.add_argument("-o", default="clip.mp4")
    args = ap.parse_args(argv)
    if args.cmd in ("index", "clip") and not shutil.which("ffmpeg"):
        ap.error("ffmpeg not found on PATH")
    if args.cmd == "index" and not shutil.which("ffprobe"):
        ap.error("ffprobe not found on PATH")
    if args.cmd == "serve" and not 1 <= args.port <= 65535:
        ap.error("port must be between 1 and 65535")
    if args.cmd == "clip" and (not math.isfinite(args.start) or not math.isfinite(args.end) or not 0 <= args.start < args.end):
        ap.error("clip requires finite timestamps with 0 <= start < end")
    if args.cmd == "index" and not Path(args.path).expanduser().exists():
        ap.error("input path does not exist")
    if args.cmd == "search":
        args.query = args.query.strip()
        if not args.query:
            ap.error("search query must not be empty")
    conn = dbm.connect() if args.cmd != "clip" else None
    if args.cmd == "index":
        from . import indexer
        with closing(conn):
            for f in indexer.scan(args.path):
                with conn:
                    indexer.index_video(conn, f, args.fps, args.whisper)
    elif args.cmd == "search":
        from .search import Index
        with closing(conn):
            res = Index(conn).search(args.query, limit=args.n)
        if args.json: print(json.dumps(res, indent=2))
        else:
            for r in res:
                tag = ("V" if r["visual"] is not None else "-") + ("S" if r["speech"] else "-")
                m, sec = divmod(int(r["t"]), 60)
                print(f"[{tag}] {Path(r['video']).name} @ {m}:{sec:02d}  {(r['text'] or '')[:70]}")
    elif args.cmd == "serve":
        from .server import serve
        with closing(conn):
            serve(conn, port=args.port)
    elif args.cmd == "clip":
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(args.start), "-to", str(args.end), "-i", args.video,
                        "-c:v", "libx264", "-c:a", "aac", args.o], check=True)
        print("wrote", args.o)

import argparse, json, shutil, sys
from pathlib import Path
from . import db as dbm, indexer

def main(argv=None):
    ap = argparse.ArgumentParser(prog="framegrep", description="grep for your footage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="index a video or a folder of videos")
    a.add_argument("path"); a.add_argument("--fps", type=float, default=1.0)
    a.add_argument("--whisper", default="base", help="tiny|base|small|medium")
    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument("query"); s.add_argument("-n", type=int, default=10); s.add_argument("--json", action="store_true")
    v = sub.add_parser("serve", help="open the local web UI")
    v.add_argument("--port", type=int, default=8420)
    c = sub.add_parser("clip", help="cut a clip: framegrep clip VIDEO START END -o out.mp4")
    c.add_argument("video"); c.add_argument("start", type=float); c.add_argument("end", type=float); c.add_argument("-o", default="clip.mp4")
    args = ap.parse_args(argv)
    if not shutil.which("ffmpeg"): sys.exit("ffmpeg not found on PATH")
    conn = dbm.connect()
    if args.cmd == "index":
        for f in indexer.scan(args.path): indexer.index_video(conn, f, args.fps, args.whisper)
    elif args.cmd == "search":
        from .search import Index
        res = Index(conn).search(args.query, limit=args.n)
        if args.json: print(json.dumps(res, indent=2))
        else:
            for r in res:
                tag = ("V" if r["visual"] is not None else "-") + ("S" if r["speech"] else "-")
                m, sec = divmod(int(r["t"]), 60)
                print(f"[{tag}] {Path(r['video']).name} @ {m}:{sec:02d}  {(r['text'] or '')[:70]}")
    elif args.cmd == "serve":
        from .server import serve; serve(conn, port=args.port)
    elif args.cmd == "clip":
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(args.start), "-to", str(args.end), "-i", args.video,
                        "-c:v", "libx264", "-c:a", "aac", args.o], check=True)
        print("wrote", args.o)

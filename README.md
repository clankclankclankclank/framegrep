<img src="docs/logo.svg" alt="framegrep logo" width="88">

# framegrep

**grep for your footage.** Search hours of video by what you *see* and what's *said*, entirely on your own machine.

```
$ framegrep index ~/Footage
$ framegrep search "whiteboard diagram" -n 3
[V-] standup.mp4 @ 12:41
[VS] standup.mp4 @ 31:07  ...so this is the architecture we landed on
$ framegrep serve          # local UI at http://127.0.0.1:8420
```

`V` = matched visually, `S` = matched in the transcript, `VS` = both (ranked highest).

## Why

Every footage library grows past the point where anyone can find anything in it. Cloud tools solve that by uploading your files. framegrep doesn't: no account, no API key, no upload, no server.

## How it works

**Indexing** (once per file, resumable, skips unchanged files):

1. `ffmpeg` samples frames (1 fps by default) and decodes audio.
2. **OpenCLIP** (ViT-B/32) embeds every frame into a 512-d vector. On Apple Silicon it runs on the GPU (MPS), on NVIDIA it uses CUDA.
3. **Whisper** (via faster-whisper, int8) transcribes speech with timestamps.
4. Everything lands in one SQLite file: vectors, plus an FTS5 table for transcript lines.

**Searching** (milliseconds):

1. Your text query is embedded by the same CLIP model, so words and frames share one vector space.
2. Cosine similarity ranks frames; SQLite FTS5 BM25 ranks transcript lines.
3. The two rankings are merged with **reciprocal rank fusion**. Hits within 4 seconds of each other collapse into one result, scored by their best rank per signal, so a clip that is both seen and said ranks first.

## Install

Needs Python 3.10+ and `ffmpeg` on your PATH.

```bash
git clone https://github.com/clankclankclankclank/framegrep && cd framegrep
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
framegrep index /path/to/videos
framegrep serve
```

Models download once on first use (about 1 GB total) and are cached; after that it works offline. The index lives in `~/.framegrep` (override with `FRAMEGREP_HOME`).

## Commands

| command | what it does |
|---|---|
| `framegrep index PATH [--fps 1] [--whisper base]` | index a file or folder |
| `framegrep search "query" [-n 10] [--json]` | search from the terminal |
| `framegrep serve [--port 8420]` | local web UI: thumbnails, click to play at the timestamp |
| `framegrep clip VIDEO START END -o out.mp4` | cut a result out |

## Status and honest limits

- Indexing speed measured on an M5 Pro: a 97 s clip took about 7 s end to end with the `base` Whisper model.
- CLIP is strong on general scenes and objects and weak on specific named things (a particular character or outfit). Stylised content like games and anime ranks less reliably than live footage.
- Brute-force cosine search is fine to a few hundred thousand frames; an ANN index (HNSW) is the next step beyond that.
- Whisper can hallucinate text over music or silence. VAD filtering is on, but it isn't perfect.

## Roadmap

- [ ] Scene-cut keyframes instead of fixed-interval sampling
- [ ] Text embeddings for transcript lines (semantic, not just keyword, speech search)
- [ ] HNSW index for very large libraries
- [ ] Export results as an EDL / Framecut cut list
- [ ] Watch mode: index new files automatically

## Develop

```bash
pip install -e . pytest && pytest
```

MIT licensed.

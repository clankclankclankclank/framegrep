"""Lazy model loading. CLIP on the best available device, Whisper via faster-whisper."""

from threading import Lock

_clip_lock = Lock()
_clip = None
CLIP_NAME, CLIP_PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"

def device():
    import torch
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"

def clip():
    with _clip_lock:
        return _load_clip()


def _load_clip():
    global _clip
    if _clip is None:
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(CLIP_NAME, pretrained=CLIP_PRETRAINED)
        tok = open_clip.get_tokenizer(CLIP_NAME)
        model = model.to(device()).eval()
        _clip = (model, preprocess, tok)
    return _clip

def embed_images(images):
    import torch
    with torch.no_grad():
        model, preprocess, _ = clip()
        x = torch.stack([preprocess(i) for i in images]).to(device())
        v = model.encode_image(x)
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype("float32")

def embed_text(text):
    import torch
    with torch.no_grad():
        model, _, tok = clip()
        v = model.encode_text(tok([text]).to(device()))
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype("float32")[0]

_whisper = None
_whisper_size = None
def whisper(size="base"):
    global _whisper, _whisper_size
    if _whisper is None or _whisper_size != size:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(size, device="cpu", compute_type="int8")
        _whisper_size = size
    return _whisper

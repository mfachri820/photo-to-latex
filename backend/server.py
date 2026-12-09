"""
Photo -> LaTeX backend.

Runs the TexTeller image-to-LaTeX model (handles printed AND handwritten math)
behind a small HTTP API that the Google Docs sidebar talks to.

Endpoints
  GET  /health                  -> {"ok": true, "model_loaded": bool}
  POST /predict                 -> {"latex": "...", "ms": 1234}
       body: {"image": "<data URL or base64>", "enhance": true}
       header: X-API-Key: <key>   (required when an API key is configured)
  GET  /capture?session=<id>    -> webcam page (used when the sidebar can't open the camera itself)
  POST /session/<id>            -> camera page uploads the photo here
  GET  /session/<id>            -> sidebar polls this to pick the photo up

Run:  python server.py            (or start.ps1, which also opens a public HTTPS tunnel)
"""

from __future__ import annotations

import base64
import io
import os
import re
import secrets
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8000"))
NUM_BEAMS = int(os.environ.get("NUM_BEAMS", "3"))  # higher = slightly better, slower
MAX_SIDE = 1600  # downscale huge photos before inference
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


# --------------------------------------------------------------------------- API key
def _load_api_key() -> str:
    """API key protects /predict when the server is exposed through a public tunnel.
    Set API_KEY="" to disable. Otherwise it is read from / saved to backend/.api_key."""
    if "API_KEY" in os.environ:
        return os.environ["API_KEY"]
    key_file = HERE / ".api_key"
    if key_file.exists():
        return key_file.read_text().strip()
    key = secrets.token_urlsafe(18)
    key_file.write_text(key)
    return key


API_KEY = _load_api_key()


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Missing or wrong API key (see backend/.api_key)")


# --------------------------------------------------------------------------- model
class Model:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.device = None
        self.model_dir: str | None = None
        self.error: str | None = None

    def load(self) -> None:
        try:
            import torch
            from texteller import load_model, load_tokenizer

            torch.set_num_threads(max(1, os.cpu_count() or 1))
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # MODEL_DIR = a fine-tuned model folder (see training/); unset = pretrained TexTeller
            model_dir = os.environ.get("MODEL_DIR") or None
            self.model_dir = model_dir
            print(f"[model] loading {model_dir or 'TexTeller'} on {self.device} (first run downloads ~1 GB)...")
            t = time.time()
            self.model = load_model(model_dir, use_onnx=False)
            self.tokenizer = load_tokenizer()
            print(f"[model] ready in {time.time() - t:.1f}s")
        except Exception as e:  # keep the server up so /health can report the problem
            self.error = f"{type(e).__name__}: {e}"
            print(f"[model] FAILED to load: {self.error}")

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, rgb: np.ndarray) -> str:
        from texteller import img2latex

        with self._lock:  # one inference at a time; the model isn't re-entrant on CPU anyway
            out = img2latex(
                self.model,
                self.tokenizer,
                [rgb],
                device=self.device,
                out_format="latex",
                num_beams=NUM_BEAMS,
            )
        return out[0].strip()


MODEL = Model()


# --------------------------------------------------------------------------- image handling
def decode_image(data: str) -> Image.Image:
    if "," in data and data.lstrip().startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data, validate=False)
    except Exception:
        raise HTTPException(400, "image is not valid base64")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image too large")
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)  # phone photos carry rotation in EXIF
    except Exception:
        raise HTTPException(400, "could not read image")
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def enhance_photo(img: Image.Image) -> Image.Image:
    """Make a phone photo look more like a clean scan:
    flatten uneven lighting/shadows, then stretch contrast. Ink stays dark, paper turns white."""
    gray = img.convert("L")
    w, h = gray.size
    radius = max(8, max(w, h) // 25)
    background = gray.filter(ImageFilter.GaussianBlur(radius))
    g = np.asarray(gray, dtype=np.float32)
    b = np.asarray(background, dtype=np.float32) + 1.0
    flat = np.clip(g / b * 255.0, 0, 255).astype(np.uint8)
    out = ImageOps.autocontrast(Image.fromarray(flat), cutoff=1)
    return out.convert("RGB")


def prepare(img: Image.Image, enhance: bool) -> np.ndarray:
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if enhance:
        img = enhance_photo(img)
    return np.asarray(img, dtype=np.uint8)


def clean_latex(s: str) -> str:
    s = s.strip()
    # strip wrapping $...$ / $$...$$ / \[...\] if the model emits them
    for pat in (r"^\$\$(.*)\$\$$", r"^\$(.*)\$$", r"^\\\[(.*)\\\]$", r"^\\\((.*)\\\)$"):
        m = re.match(pat, s, re.S)
        if m:
            s = m.group(1).strip()
            break
    return s


# --------------------------------------------------------------------------- app
app = FastAPI(title="Photo to LaTeX")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # the Docs sidebar is served from *.googleusercontent.com
    allow_methods=["*"],
    allow_headers=["*"],
    # Lets Chrome reach http://localhost from the https sidebar, where Chrome allows that at all.
    allow_private_network=True,
)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=MODEL.load, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "model_loaded": MODEL.ready, "error": MODEL.error, "key_required": bool(API_KEY),
            "model": MODEL.model_dir or "pretrained TexTeller"}


class PredictIn(BaseModel):
    image: str
    enhance: bool = True


@app.post("/predict", dependencies=[Depends(require_key)])
def predict(body: PredictIn):
    if not MODEL.ready:
        msg = MODEL.error or "model is still loading, try again in a few seconds"
        raise HTTPException(503, msg)
    t = time.time()
    rgb = prepare(decode_image(body.image), body.enhance)
    latex = clean_latex(MODEL.predict(rgb))
    return {"latex": latex, "ms": int((time.time() - t) * 1000)}


# --------------------------------------------------------------------------- camera hand-off
# Google Docs sidebars usually can't use the camera (iframe permission policy), so the sidebar
# opens /capture in a popup; the popup uploads the photo under a random session id and the
# sidebar polls for it. The same flow will power the phone/QR-code option later.
SESSIONS: dict[str, tuple[float, str]] = {}
SESSION_TTL = 600
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def _gc_sessions() -> None:
    now = time.time()
    for k in [k for k, (t, _) in SESSIONS.items() if now - t > SESSION_TTL]:
        SESSIONS.pop(k, None)


class SessionIn(BaseModel):
    image: str


@app.post("/session/{sid}")
def put_session(sid: str, body: SessionIn):
    if not SESSION_RE.match(sid):
        raise HTTPException(400, "bad session id")
    if len(body.image) > MAX_UPLOAD_BYTES * 4 // 3 + 100:
        raise HTTPException(413, "image too large")
    _gc_sessions()
    if len(SESSIONS) > 200:
        raise HTTPException(429, "too many pending sessions")
    SESSIONS[sid] = (time.time(), body.image)
    return {"ok": True}


@app.get("/session/{sid}")
def get_session(sid: str):
    _gc_sessions()
    item = SESSIONS.pop(sid, None)
    if not item:
        return JSONResponse({"ready": False})
    return {"ready": True, "image": item[1]}


@app.get("/capture", response_class=HTMLResponse)
def capture_page():
    return (HERE / "capture.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn

    print("=" * 64)
    print(f" Photo -> LaTeX backend on http://localhost:{PORT}")
    print(f" API key: {API_KEY or '(disabled)'}")
    print("=" * 64)
    uvicorn.run(app, host="0.0.0.0", port=PORT)

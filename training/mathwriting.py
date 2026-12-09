"""
MathWriting (2024) dataset reader for fine-tuning an image -> LaTeX model.

MathWriting stores *online* handwriting (pen strokes) in InkML files. TexTeller is an *offline* model
(it reads pictures), so we rasterize the strokes into images on the fly. Nothing is pre-rendered, so the
full dataset (630k inks) needs no extra disk space beyond the download.

Dataset: https://github.com/google-research/google-research/tree/master/mathwriting
License: CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike).
Paper:   Gervais, Fadeeva, Maksai. "MathWriting: A Dataset For Handwritten Mathematical Expression
         Recognition", arXiv:2404.10690.
"""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

NS = "{http://www.w3.org/2003/InkML}"
SPLITS = ("train", "synthetic", "symbols", "valid", "test")

# The pretrained TexTeller writes display math wrapped as \[ ... \] (the server strips it again).
# Training targets use the same wrapper so we adapt the model instead of first un-teaching its
# convention: measured loss on a sample was 5.1 for the bare label vs 1.2 with the wrapper.
WRAP_OPEN, WRAP_CLOSE = r"\[", r"\]"


def unwrap(latex: str) -> str:
    r"""Remove a \[ ... \], \( ... \), $...$ or $$...$$ wrapper from a prediction (as backend/server.py does)."""
    s = latex.strip()
    for pat in (r"^\$\$(.*)\$\$$", r"^\$(.*)\$$", r"^\\\[(.*)\\\]$", r"^\\\((.*)\\\)$"):
        m = re.match(pat, s, re.S)
        if m:
            return m.group(1).strip()
    return s


# --------------------------------------------------------------------------- InkML
def parse_inkml(path: str | Path) -> tuple[list[list[tuple[float, float]]], str]:
    """Return (strokes, label). Each stroke is a list of (x, y). The label is the dataset's
    `normalizedLabel` (the intended training target); `label` is used when it is missing (symbols/)."""
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "") for a in root.iter(NS + "annotation")}
    strokes = []
    for trace in root.iter(NS + "trace"):
        pts = []
        for p in (trace.text or "").split(","):
            v = p.split()
            if len(v) >= 2:
                pts.append((float(v[0]), float(v[1])))  # x, y (the third value is time, unused)
        if pts:
            strokes.append(pts)
    label = (ann.get("normalizedLabel") or ann.get("label") or "").strip()
    return strokes, label


# --------------------------------------------------------------------------- rasterizing
def render_ink(
    strokes: list[list[tuple[float, float]]],
    rng: np.random.Generator | None = None,
    long_side: int = 640,
    pad: int = 24,
    augment: bool = False,
) -> np.ndarray:
    """Draw strokes as dark ink on a light background; returns an RGB uint8 array.

    With `augment=True` it randomly tilts / shears / rescales the handwriting, varies the pen width and
    paper/ink brightness, and adds a little blur and noise, so the model sees more variety than the
    (clean, white-background) renders. TexTeller trims the white border and resizes to 448 px itself.
    """
    pts = [np.asarray(s, dtype=np.float64) for s in strokes]
    ss = 2  # supersampling factor for smooth, anti-aliased lines
    pen = 4.0
    paper, ink = 255, 0

    if augment and rng is not None:
        allp = np.concatenate(pts)
        c = (allp.min(0) + allp.max(0)) / 2
        ang = np.deg2rad(rng.uniform(-4, 4))
        shear = rng.uniform(-0.12, 0.12)
        sx, sy = rng.uniform(0.9, 1.1, size=2)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        shr = np.array([[1.0, shear], [0.0, 1.0]])
        mat = (rot @ shr) @ np.diag([sx, sy])
        pts = [(p - c) @ mat.T for p in pts]
        pen = rng.uniform(3.0, 6.5)
        paper = int(rng.integers(225, 256))
        ink = int(rng.integers(10, 70))

    allp = np.concatenate(pts)
    lo, hi = allp.min(0), allp.max(0)
    size = np.maximum(hi - lo, 1e-3)
    scale = (long_side - 2 * pad) / float(size.max())
    w = int(size[0] * scale) + 2 * pad
    h = int(size[1] * scale) + 2 * pad

    img = Image.new("L", (w * ss, h * ss), paper)
    draw = ImageDraw.Draw(img)
    width = max(1, int(round(pen * ss)))
    r = width / 2
    for p in pts:
        xy = [((x - lo[0]) * scale + pad) * ss for x in p[:, 0]]
        yy = [((y - lo[1]) * scale + pad) * ss for y in p[:, 1]]
        coords = list(zip(xy, yy))
        if len(coords) > 1:
            draw.line(coords, fill=ink, width=width, joint="curve")
        for cx, cy in (coords[0], coords[-1]):  # round caps
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ink)
    img = img.resize((w, h), Image.LANCZOS)

    if augment and rng is not None:
        if rng.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
        arr = np.asarray(img, dtype=np.float32)
        if rng.random() < 0.5:
            arr = arr + rng.normal(0, rng.uniform(1, 4), arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def ink_file_to_array(path: str | Path) -> tuple[np.ndarray, str]:
    """Clean (no augmentation) render of one InkML file plus its label. Used for evaluation."""
    strokes, label = parse_inkml(path)
    return render_ink(strokes), label


# --------------------------------------------------------------------------- torch dataset
class MathWritingDataset(torch.utils.data.Dataset):
    """Items: {"pixel_values": FloatTensor[1,448,448], "input_ids": [<s>, ..., </s>]}."""

    def __init__(
        self,
        root: str | Path,
        splits: list[str],
        tokenizer,
        max_samples: int | None = None,
        augment: bool = False,
        seed: int = 0,
        max_tokens: int = 256,
    ) -> None:
        self.root = Path(root)
        files: list[Path] = []
        for s in splits:
            d = self.root / s
            if not d.is_dir():
                have = sorted(p.name for p in self.root.iterdir() if p.is_dir()) if self.root.is_dir() else []
                raise FileNotFoundError(f"{d} not found. Folders under {self.root}: {have or 'none'}")
            files += sorted(d.glob("*.inkml"))
        if not files:
            raise FileNotFoundError(f"No .inkml files under {self.root}/{splits}")
        random.Random(seed).shuffle(files)
        self.files = files[:max_samples] if max_samples else files
        self.tokenizer = tokenizer
        self.augment = augment
        self.seed = seed
        self.max_tokens = max_tokens
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        from texteller.utils import transform  # same preprocessing the model uses at inference

        rng = np.random.default_rng((self.seed, idx, self.epoch))
        for k in range(len(self.files)):  # skip unusable samples (empty / too long) by moving on
            path = self.files[(idx + k) % len(self.files)]
            try:
                strokes, label = parse_inkml(path)
                if not strokes or not label:
                    continue
                ids = self.tokenizer(WRAP_OPEN + label + WRAP_CLOSE)["input_ids"]  # [<s>, ..., </s>]
                if len(ids) > self.max_tokens:
                    continue
                img = render_ink(strokes, rng=rng, augment=self.augment)
                pixel_values = transform([img])[0]
                return {"pixel_values": pixel_values, "input_ids": ids}
            except Exception:
                continue
        raise RuntimeError("no usable samples found")

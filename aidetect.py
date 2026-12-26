"""
AI-image check: how likely an image (or a screen grab of a Reel / TikTok frame) is AI-generated.

  Detector   A small head on CLIP ViT-L/14 (224 px) image embeddings, the "universal fake detector" recipe
             of Ojha et al., CVPR 2023 (2.4x faster than the 336 px CLIP that CMMD uses).
             Trained by tools/train_aidetect.py on features from tools/aidetect_data.py, with every
             training image degraded the way social apps and screen capture degrade them (downscale,
             JPEG, double JPEG, blur), so the score holds up on compressed frames.
  Regions    On a web page or feed, each picture / video on screen (find_regions) is scored separately and
             boxed. A single full-frame picture gets a 3x3 grid of overlapping crops instead (shown only;
             its score is the whole-frame one, which is what the evaluation measures).
  Evidence   Plain image math, shown alongside the score but not used to compute it: the frequency
             spectrum (generators' upsampling layers leave periodic peaks and odd high-frequency energy),
             and the high-pass noise residual (camera sensor noise is fairly uniform across a photo;
             generated images often have smooth, noise-free regions).

The score is a likelihood, never proof: re-encoding, filters, screenshots of screenshots and generators
newer than the training data all reduce accuracy. aidetect_eval.json has the measured numbers.
"""
from __future__ import annotations

import base64
import io
import json
import random
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageFilter

import fid_tester as ft

MODELS = Path(__file__).resolve().parent / "data" / "vision_models"
HEAD_PATH = MODELS / "aidetect.pt"
EVAL_PATH = MODELS / "aidetect_eval.json"
EMBED_DIM = 768
BACKBONE = "openai/clip-vit-large-patch14"
RES = 224


# --------------------------------------------------------------------------- #
# Degradations (training augmentation + fixed evaluation levels)
# --------------------------------------------------------------------------- #
def _resize_long(img: Image.Image, side: int) -> Image.Image:
    w, h = img.size
    s = side / max(w, h)
    if s >= 1:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Random 'posted to a social app, then grabbed off a screen' degradation."""
    img = img.convert("RGB")
    if rng.random() < 0.15:  # portrait crop, like a 9:16 Reel
        w, h = img.size
        if w > h * 0.6:
            cw = int(h * 9 / 16)
            x = rng.randint(0, max(0, w - cw))
            img = img.crop((x, 0, x + cw, h))
    # One shared size range for every source, so image size can't tell real from generated.
    img = _resize_long(img, rng.randint(360, 720))
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.9:
        img = _jpeg(img, rng.randint(30, 95))
    if rng.random() < 0.3:  # re-upload: rescale + compress again
        w, h = img.size
        s = rng.uniform(0.7, 0.95)
        img = _jpeg(img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC), rng.randint(40, 90))
    return img


LEVELS = {
    "clean": lambda im: im.convert("RGB"),
    "reel": lambda im: _jpeg(_resize_long(im.convert("RGB"), 720), 70),
    "heavy": lambda im: _jpeg(_jpeg(_resize_long(im.convert("RGB"), 480), 50), 40),
}


def clip_input(img: Image.Image) -> np.ndarray:
    """Centre square crop, bicubic resize to 224, HWC float32 in [0, 1] (as fid_tester.clip_preprocess, at 224)."""
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.convert("RGB").crop((left, top, left + s, top + s)).resize((RES, RES), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


class Backbone:
    """CLIP ViT-L/14 image embeddings (768-d, unit norm). Callers hold the GPU lock (see init)."""

    def __init__(self, device):
        import torch
        from transformers import CLIPVisionModelWithProjection
        self.device = device
        self.model = CLIPVisionModelWithProjection.from_pretrained(BACKBONE, attn_implementation="sdpa").to(device).eval()
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def __call__(self, batch):
        """batch: float tensor (B, 3, 224, 224) in [0, 1]."""
        import torch
        with torch.no_grad():
            x = (batch.to(self.device) - self.mean) / self.std
            e = self.model(pixel_values=x).image_embeds.float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


# --------------------------------------------------------------------------- #
# Head
# --------------------------------------------------------------------------- #
def make_head(kind: str = "mlp"):
    import torch.nn as nn
    if kind == "linear":
        return nn.Linear(EMBED_DIM, 1)
    return nn.Sequential(nn.Linear(EMBED_DIM, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))


class Detector:
    def __init__(self, backbone, gpu_lock):
        import torch
        ck = torch.load(HEAD_PATH, map_location="cpu", weights_only=False)
        self.head = make_head(ck["kind"])
        self.head.load_state_dict(ck["state"])
        self.head.eval()
        self.temperature = float(ck.get("temperature", 1.0))
        self.threshold = float(ck.get("threshold", 0.5))
        self.meta = {k: ck[k] for k in ("trained", "sources", "kind") if k in ck}
        self.backbone, self.lock = backbone, gpu_lock

    def probs(self, emb: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            z = self.head(torch.from_numpy(np.asarray(emb, np.float32))).squeeze(-1) / self.temperature
            return torch.sigmoid(z).numpy()

    def check(self, frames: list) -> dict:
        """Score frames of one screen grab / image / video (one CLIP batch).

        When the frame holds several pictures (a web page, a feed), each picture found by find_regions is
        scored on its own, in every frame. Otherwise the whole frame is scored, plus a 3x3 grid of
        overlapping crops of the middle frame for the region map."""
        import torch
        frames = [f.convert("RGB") for f in frames]
        mid = frames[len(frames) // 2]
        regions = find_regions(mid)
        n = len(frames)
        if regions:
            crops = []
            for f in frames:
                w, h = f.size
                crops += [f.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))) for x0, y0, x1, y1 in regions]
        else:
            w, h = mid.size
            cw, ch = max(1, int(w * 0.5)), max(1, int(h * 0.5))
            crops = frames + [mid.crop((int((w - cw) * c / 2), int((h - ch) * r / 2),
                                        int((w - cw) * c / 2) + cw, int((h - ch) * r / 2) + ch))
                              for r in range(3) for c in range(3)]
        batch = torch.from_numpy(np.stack([clip_input(c) for c in crops])).permute(0, 3, 1, 2)
        with self.lock:
            emb = self.backbone(batch)
        p = self.probs(emb)
        if regions:
            per = p.reshape(n, len(regions))  # frames x regions
            e = emb.reshape(n, len(regions), -1)[n // 2]
            return {"regions": [{"box": list(r), "likelihood": float(per[:, i].mean()), "emb": e[i]} for i, r in enumerate(regions)],
                    "frames": [float(x) for x in per.max(axis=1)], "grid": [], "emb": None}
        # The score is the whole-frame one (what aidetect_eval.json measures); the grid is shown, not mixed in.
        return {"regions": [], "frames": [float(x) for x in p[:n]], "emb": emb[n // 2],
                "grid": [[float(p[n + r * 3 + c]) for c in range(3)] for r in range(3)]}


# --------------------------------------------------------------------------- #
# Regions: the pictures / videos inside a screen grab (a web page, a feed)
# --------------------------------------------------------------------------- #
REGION_MIN_SIDE = 0.12   # of the frame's shorter side
REGION_MIN_AREA = 0.02   # of the frame
MAX_REGIONS = 6


def _photo_like(rgb: np.ndarray) -> bool:
    """Continuous-tone content (a photo / video frame), not a flat panel or text on a background."""
    g = rgb.mean(axis=2)
    if g.std() < 12:
        return False
    q = (rgb // 16).astype(np.int32)
    codes = (q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]).ravel()
    top = np.bincount(codes).max() / codes.size
    return top < 0.35  # text / UI panels are dominated by one background colour


def _components(rgb: np.ndarray, depth: int) -> list:
    """Solid non-background blobs in rgb (H, W, 3) as pixel boxes; flat panels (cards) are searched inside."""
    import cv2
    h, w = rgb.shape[:2]
    q = (rgb // 8).astype(np.int32)
    codes = q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]
    bg = np.bincount(codes.ravel()).argmax()
    bgc = np.array([bg // 1024, (bg // 32) % 32, bg % 32]) * 8 + 4
    diff = np.abs(rgb.astype(np.int16) - bgc).max(axis=2)
    mask = (diff > 14).astype(np.uint8)
    # Opening removes thin strokes (text, icons, borders); solid pictures survive.
    k = max(5, round(min(h, w) / 90))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if min(bw, bh) < 48 or area < 0.35 * bw * bh:
            continue
        crop = rgb[y:y + bh, x:x + bw]
        if _photo_like(crop):
            out.append((x, y, x + bw, y + bh))
        elif depth > 0 and bw * bh > 0.02 * h * w:  # a flat card or panel: look for pictures inside it
            out += [(x + a, y + b, x + c, y + d) for a, b, c, d in _components(crop, depth - 1)]
    return out


def find_regions(img: Image.Image) -> list:
    """Pictures / videos inside a screen grab (a web page, a feed), as (x0, y0, x1, y1) fractions, largest first.

    The page background is its most common colour; anything else is content. Text and icons are thin and
    vanish under a morphological opening, pictures are solid and stay. Each solid blob that is
    continuous-tone is a region; flat ones (cards, panels, headers) are searched again with their own
    background. Returns [] when the whole frame is one picture or nothing photo-like is found."""
    rgb = np.asarray(_resize_long(img.convert("RGB"), 960), dtype=np.uint8)
    h, w = rgb.shape[:2]
    boxes = _components(rgb, depth=2)
    short = min(h, w)
    out = []
    for x0, y0, x1, y1 in boxes:
        if min(x1 - x0, y1 - y0) < REGION_MIN_SIDE * short or (x1 - x0) * (y1 - y0) < REGION_MIN_AREA * h * w:
            continue
        out.append((x0 / w, y0 / h, x1 / w, y1 / h))
    out.sort(key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))
    if len(out) == 1 and (out[0][2] - out[0][0]) * (out[0][3] - out[0][1]) > 0.8:
        return []  # the frame is the picture
    return out[:MAX_REGIONS]


# --------------------------------------------------------------------------- #
# Evidence: the image math
# --------------------------------------------------------------------------- #
def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def evidence(img: Image.Image, size: int = 512) -> dict:
    g = np.asarray(_resize_long(img.convert("L"), size), dtype=np.float32) / 255.0
    h, w = g.shape
    # Frequency spectrum of the luminance (Hann window to suppress edge leakage).
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2((g - g.mean()) * win))
    mag = np.log1p(np.abs(f))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    power = np.abs(f) ** 2
    high = float(power[(r > 0.5) & (r <= 1)].sum() / max(power[r <= 1].sum(), 1e-12))
    # Periodic peaks: strongest high-band bins relative to the typical bin at the same radius.
    band = (r > 0.25) & (r <= 0.95)
    rb = np.clip((r * 64).astype(int), 0, 64)
    med = np.zeros(65, np.float32)
    for k in np.unique(rb[band]):
        med[k] = np.median(mag[band & (rb == k)])
    excess = np.where(band, mag - med[rb], 0)
    peak = float(np.percentile(excess[band], 99.9)) if band.any() else 0.0
    spec = mag / max(mag.max(), 1e-6)
    spec_img = (np.clip(spec ** 1.5, 0, 1) * 255).astype(np.uint8)
    # Noise residual: image minus a 3x3 median; local spread in 16 px blocks.
    from scipy.ndimage import median_filter, uniform_filter
    res = g - median_filter(g, size=3)
    local = np.sqrt(np.maximum(uniform_filter(res ** 2, 16), 0))
    lo, hi = np.percentile(local, [2, 98])
    noise_img = (np.clip((local - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    flat = float((local < max(np.percentile(local, 50) * 0.35, 1e-4)).mean())  # share of near noise-free area
    cv = float(local.std() / max(local.mean(), 1e-6))
    return {
        "spectrum_png": _png_b64(spec_img),
        "noise_png": _png_b64(noise_img),
        "high_freq_share": high,
        "spectral_peaks": peak,
        "noise_flat_share": flat,
        "noise_unevenness": cv,
    }


def load_eval() -> dict:
    try:
        return json.loads(EVAL_PATH.read_text())
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# API (/api/aicheck): used by the AI check page and the Mac app's screen overlay
# --------------------------------------------------------------------------- #

router = APIRouter(prefix="/api/aicheck")
_GPU_LOCK = threading.Lock()  # replaced by app.py's lock, shared with every other GPU model
_BACKBONE = None
_DET = None
_DET_LOCK = threading.Lock()
_RESULTS: "OrderedDict[str, dict]" = OrderedDict()
MAX_FRAMES = 8
# Live overlay sessions: the Mac app re-checks the screen about once a second. A picture seen again (same CLIP
# embedding, wherever it moved to) keeps its recent scores, so labels are steady while you scroll; new content
# (the next Reel, a new post) starts fresh.
_SESSIONS: "OrderedDict[str, dict]" = OrderedDict()
SAME_CONTENT = 0.92  # cosine between CLIP embeddings of the same picture across ticks
TRACK_LEN = 8


def _track(session: str, items: list) -> None:
    """items: dicts with 'emb' and 'likelihood'; replaces each likelihood by its track's running mean."""
    now = time.time()
    for k in [k for k, v in _SESSIONS.items() if now - v["t"] > 60]:
        del _SESSIONS[k]
    st = _SESSIONS.setdefault(session, {"tracks": [], "t": now})
    _SESSIONS.move_to_end(session)
    while len(_SESSIONS) > 8:
        _SESSIONS.popitem(last=False)
    st["t"] = now
    old, new = st["tracks"], []
    for it in items:
        sims = [float(np.dot(t["emb"], it["emb"])) for t in old]
        j = int(np.argmax(sims)) if sims else -1
        if j >= 0 and sims[j] >= SAME_CONTENT:
            t = old.pop(j)
            t["scores"] = (t["scores"] + [it["likelihood"]])[-TRACK_LEN:]
            t["emb"] = it["emb"]
        else:
            t = {"emb": it["emb"], "scores": [it["likelihood"]]}
        new.append(t)
        it["likelihood"] = float(np.mean(t["scores"]))
        it["seen"] = len(t["scores"])
    st["tracks"] = new  # pictures no longer on screen are forgotten


def init(gpu_lock):
    global _GPU_LOCK
    _GPU_LOCK = gpu_lock


def _transformers_ok() -> bool:
    return ft.clip_available()


def _detector() -> Detector:
    global _DET, _BACKBONE
    with _DET_LOCK:
        if _BACKBONE is None:
            with _GPU_LOCK:  # moving weights to the GPU counts as GPU work too
                _BACKBONE = Backbone(ft.pick_device(None))
        if _DET is None or _DET.mtime != HEAD_PATH.stat().st_mtime:  # pick up a retrained head
            _DET = Detector(_BACKBONE, _GPU_LOCK)
            _DET.mtime = HEAD_PATH.stat().st_mtime
    return _DET


def verdict(p: float) -> str:
    return "Likely AI-generated" if p >= 0.7 else "Likely real" if p < 0.3 else "Unsure"


def _region_summary(regions: list) -> str:
    if not regions:
        return ""
    n, ai = len(regions), sum(r["likelihood"] >= 0.7 for r in regions)
    unsure = sum(0.3 <= r["likelihood"] < 0.7 for r in regions)
    pics = f"{n} picture{'s' if n > 1 else ''}"
    if ai:
        return f"{ai} of {pics} on screen look{'s' if ai == 1 else ''} AI-made"
    if unsure:
        return f"{unsure} of {pics} on screen {'is' if unsure == 1 else 'are'} unclear"
    return f"{pics} on screen, none look AI-made"


def _thumb(img: Image.Image) -> str:
    t = img.convert("RGB").copy()
    t.thumbnail((640, 640))
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _summary(ev: dict) -> dict:
    """The headline accuracy numbers from aidetect_eval.json, for the UI."""
    lv = ev.get("levels", {})
    out = {k: {"auc": v.get("auc"), "accuracy": v.get("balanced_accuracy"),
               "false_alarm": float(np.mean([x["rate"] for x in v.get("false_alarm_on_real", {}).values()] or [np.nan]))}
           for k, v in lv.items()}
    unseen = ev.get("unseen_generators_reel", {})
    reg = ev.get("regions_reel") or {}
    return {"levels": out, "unseen_caught": {g: v.get("caught") for g, v in unseen.items()},
            "regions": {"accuracy": reg.get("balanced_accuracy"), "auc": reg.get("auc")} if reg else None,
            "evidence_reference": ev.get("evidence_reference")}


@router.get("/status")
def status():
    ok = _transformers_ok()
    ev = load_eval()
    return {"ready": HEAD_PATH.is_file() and ok, "clip": ok, "trained": HEAD_PATH.is_file(),
            "model": "CLIP ViT-L/14 + trained head", "accuracy": _summary(ev) if ev else None}


@router.post("/check")
def check(frames: list[UploadFile] = File(...), source: str = Form("upload"), label: str = Form(""),
          session: str = Form("")):
    """Score 1-8 frames (one image, or frames sampled from a video / the screen) and keep the result.
    With a session (the Mac overlay's live mode), scores are smoothed per picture across calls and the
    result is kept under the session id, so Details shows the latest."""
    if not HEAD_PATH.is_file() or not _transformers_ok():
        raise HTTPException(503, "The AI-image detector isn't trained yet: run tools/aidetect_data.py, then tools/train_aidetect.py.")
    t0 = time.time()
    imgs = []
    for f in frames[:MAX_FRAMES]:
        try:
            imgs.append(ft.open_image(io.BytesIO(f.file.read())))
        except Exception as e:
            raise HTTPException(400, f"Could not read {f.filename or 'frame'}: {e}") from e
    if not imgs:
        raise HTTPException(400, "No frames")
    out = _detector().check(imgs)
    regions = out["regions"]
    whole = {"emb": out["emb"], "likelihood": float(np.mean(out["frames"]))}
    if session:
        _track(session[:40], regions if regions else [whole])
    for r in regions:
        r.pop("emb", None)
        r["verdict"] = verdict(r["likelihood"])
    # With several pictures on screen, the headline is the most AI-looking one.
    p = max(r["likelihood"] for r in regions) if regions else whole["likelihood"]
    mid = imgs[len(imgs) // 2]
    res = {"id": session[:40] or uuid.uuid4().hex[:10], "time": time.time(), "source": source[:20], "label": label[:120],
           "likelihood": p, "verdict": verdict(p), "summary": _region_summary(regions), "regions": regions,
           "frames": out["frames"], "grid": out["grid"],
           "size": list(mid.size), "evidence": evidence(mid), "thumb": _thumb(mid),
           "seconds": round(time.time() - t0, 2), "seen": whole.get("seen", 1)}
    _RESULTS[res["id"]] = res
    _RESULTS.move_to_end(res["id"])
    while len(_RESULTS) > 30:
        _RESULTS.popitem(last=False)
    return res


@router.get("/results")
def results():
    return [{k: r[k] for k in ("id", "time", "source", "label", "likelihood", "verdict", "thumb")} for r in reversed(_RESULTS.values())]


@router.get("/result/{rid}")
def result(rid: str):
    if rid == "latest" and _RESULTS:
        return next(reversed(_RESULTS.values()))
    if rid not in _RESULTS:
        raise HTTPException(404, "That result has expired (only the last 30 are kept).")
    return _RESULTS[rid]

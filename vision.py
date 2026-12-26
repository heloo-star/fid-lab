"""
Live recognition for the Recognize tab: finds objects and faces in camera frames and names them
with your own training data.

  Objects    torchvision Faster R-CNN trained on COCO (80 object types): MobileNetV3-Large FPN ("fast", ~75 MB)
             or ResNet50-FPN v2 ("accurate", ~170 MB). Weights download once into data/vision_models/.
             Plus the everyday-objects detector (phones, water bottles, keys, wallets, glasses, earbuds, ...),
             trained on Open Images + LVIS by tools/everyday_data.py and tools/train_everyday.py
             (data/vision_models/everyday.pth). Each class is shown from whichever detector measured better on
             held-out images (_routes), then boxes are tracked across frames.
  Faces      OpenCV YuNet detector + SFace recogniser (data/face_models/, already used by tools/face_fmr.py).
  Your data  Classes you teach (camera snapshots, uploaded images, or any image set recorded in History).
             Objects are matched by CLIP ViT-L/14 image embeddings (the same model CMMD uses), faces by SFace.
             Stored in data/vision/.
  Inspect    Any detection can be looked up against the app's training data: the closest FFHQ / CelebA-HQ
             benchmark faces (Inception features, as everywhere else in FID Lab) and the closest images in
             your recorded image sets (CLIP).
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel

import benchmarks as bm
import fid_tester as ft
import store

VISION = store.DATA / "vision"
EXAMPLES = VISION / "examples"
CLASSES_JSON = VISION / "classes.json"
MODELS_DIR = store.DATA / "vision_models"
FACE_MODELS = store.DATA / "face_models"
YUNET = FACE_MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = FACE_MODELS / "face_recognition_sface_2021dec.onnx"
SFACE_SAME = 0.363  # OpenCV's published cosine threshold for "same person"
MAX_SIDE = 960  # frames are downscaled to this before detection

router = APIRouter(prefix="/api/vision")
_CLIP = None       # shared CLIP extractor from app.py (None when transformers is missing)
_INCEPTION = None  # shared Inception extractor from app.py
_GPU_LOCK = threading.Lock()  # replaced by app.py's lock, shared with Inception and CLIP


def init(inception, clip, gpu_lock):
    global _INCEPTION, _CLIP, _GPU_LOCK
    _INCEPTION, _CLIP, _GPU_LOCK = inception, clip, gpu_lock
    EXAMPLES.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Models (loaded on first use)
# --------------------------------------------------------------------------- #
EVERYDAY = MODELS_DIR / "everyday.pth"            # tools/train_everyday.py
EVERYDAY_EVAL = MODELS_DIR / "everyday_eval.json"

# COCO label -> everyday-detector labels for the same kind of thing. Boxes from both detectors on one object
# are merged under the everyday label, and examples you taught on one still count on the other.
EQUIV = {"cell phone": {"cell phone"}, "bottle": {"bottle", "water bottle"}, "cup": {"cup / mug", "drinking glass"},
         "wine glass": {"drinking glass"}, "laptop": {"laptop"}, "keyboard": {"keyboard"},
         "mouse": {"computer mouse"}, "tv": {"monitor"}, "remote": {"remote", "cell phone"}, "book": {"book"},
         "backpack": {"backpack"}, "handbag": {"handbag"}, "scissors": {"scissors"}}


def _kin(label: str) -> set[str]:
    """Every label that names the same kind of object as `label`, across both detectors."""
    out = {label} | EQUIV.get(label, set())
    out |= {coco for coco, ev in EQUIV.items() if label in ev}
    return out


class _Detector:
    """kind: "fast" (COCO, MobileNetV3, ~40 ms), "accurate" (COCO, ResNet50-FPN v2, ~230 ms, box mAP 46.7 vs 32.8)
    or "everyday" (the everyday-objects model trained by tools/train_everyday.py)."""

    FILES = {"fast": "fasterrcnn_mobilenet_v3_large_fpn*.pth", "accurate": "fasterrcnn_resnet50_fpn_v2*.pth"}

    def __init__(self, kind: str):
        self.kind = kind
        self.lock = threading.Lock()
        self.model = self.labels = self.device = self.mtime = None
        self.error = None

    def weights_downloaded(self) -> bool:
        if self.kind == "everyday":
            return EVERYDAY.is_file()
        return any((MODELS_DIR / "checkpoints").glob(self.FILES[self.kind]))

    def _build(self):
        import torch
        from torchvision.models import detection as D
        torch.hub.set_dir(str(MODELS_DIR))
        if self.kind == "accurate":
            w = D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            return D.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=0.2, min_size=640, max_size=1140), w.meta["categories"]
        w = D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        if self.kind == "fast":
            return D.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.2), w.meta["categories"]
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        ck = torch.load(EVERYDAY, map_location="cpu")
        # built from the COCO weights so the frozen batch norms match the checkpoint, then overwritten by it
        m = D.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.2, min_size=ck.get("min_size", 576), max_size=ck.get("max_size", 1024))
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, len(ck["classes"]) + 1)
        m.load_state_dict(ck["state_dict"])
        return m, ["__background__"] + ck["classes"]

    def _load(self):
        import torch
        model, self.labels = self._build()
        model.eval()
        self.device = ft.pick_device(None)
        try:
            self.model = model.to(self.device)
            with torch.no_grad():
                self.model([torch.rand(3, 240, 320, device=self.device)])
        except Exception:  # some torchvision ops are missing on older MPS builds
            self.device = torch.device("cpu")
            self.model = model.to(self.device)

    def __call__(self, rgb: np.ndarray, min_score: float) -> list[dict]:
        import torch
        with self.lock:
            if self.kind == "everyday" and self.model is not None and EVERYDAY.stat().st_mtime != self.mtime:
                self.model = None  # retrained since it was loaded
            if self.model is None:
                self.mtime = EVERYDAY.stat().st_mtime if self.kind == "everyday" else None
                with _GPU_LOCK:
                    self._load()
        with _GPU_LOCK:
            x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255).to(self.device)
            with torch.no_grad():
                out = self.model([x])[0]
            out = {k: v.cpu() for k, v in out.items()}
        boxes, scores, labels = (out[k].cpu().numpy() for k in ("boxes", "scores", "labels"))
        res = []
        for (x1, y1, x2, y2), s, l in zip(boxes, scores, labels):
            name = self.labels[l]
            if s >= min_score and name not in ("N/A", "__background__"):
                res.append({"kind": "object", "label": name, "score": float(s), "src": self.kind,
                            "box": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
        return res


class _Faces:
    def __init__(self):
        self.lock = threading.Lock()
        self.det = self.rec = None

    @staticmethod
    def available() -> bool:
        return YUNET.is_file()

    def _load(self):
        import cv2
        if self.det is None:
            self.det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.7)
        if self.rec is None and SFACE.is_file():
            self.rec = cv2.FaceRecognizerSF.create(str(SFACE), "")

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        """Rows of YuNet output: x, y, w, h, 5 landmark pairs, score."""
        with self.lock:
            self._load()
            self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self.det.detect(bgr)
        return np.zeros((0, 15), np.float32) if faces is None else faces

    def embed(self, bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray | None:
        with self.lock:
            self._load()
            if self.rec is None:
                return None
            f = self.rec.feature(self.rec.alignCrop(bgr, face_row)).ravel().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-12)

    def embed_largest(self, rgb: np.ndarray) -> np.ndarray | None:
        """SFace embedding of the biggest face in an image, or None if there isn't one."""
        if not self.available():
            return None
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        faces = self.detect(bgr)
        if not len(faces):
            return None
        return self.embed(bgr, faces[np.argmax(faces[:, 2] * faces[:, 3])])


DETECTORS = {k: _Detector(k) for k in ("fast", "accurate", "everyday")}
DETECTOR = DETECTORS["fast"]
FACES = _Faces()


def _face_at(img: Image.Image, box) -> np.ndarray | None:
    """SFace embedding of the face at `box`, found by re-detecting faces in the whole frame
    (YuNet misses small faces in tight crops, and SFace needs its landmarks)."""
    if not FACES.available():
        return None
    bgr = np.ascontiguousarray(np.asarray(img)[..., ::-1])
    rows = FACES.detect(bgr)
    if not len(rows):
        return None
    best = max(rows, key=lambda r: _iou(r[:4], box))
    return FACES.embed(bgr, best) if _iou(best[:4], box) > 0.3 else None


def _clip_embed(images: list[Image.Image]) -> np.ndarray:
    import torch
    batch = np.stack([ft.clip_preprocess(im) for im in images])
    return _CLIP(torch.from_numpy(batch).permute(0, 3, 1, 2))


def _square_crop(img: Image.Image, box, pad: float = 0.1, scale: float = 1.0) -> Image.Image:
    """Square region around a box (with some context), clamped to the frame (black where it runs off the edge)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * (1 + 2 * pad) * scale
    region = (int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))
    return img.crop(region) if region[2] > region[0] and region[3] > region[1] else img


def _face_crop(img: Image.Image, box) -> Image.Image:
    """Framing close to FFHQ / CelebA-HQ (face fills about half the image, centred a bit high)."""
    x, y, w, h = box
    return _square_crop(img, (x, y + 0.08 * h, w, h), pad=0, scale=1.9)


# --------------------------------------------------------------------------- #
# Your training data: classes of example images
# --------------------------------------------------------------------------- #
_DB_LOCK = threading.Lock()
PALETTE = ["#2f5bea", "#e0731f", "#1f9e89", "#c23b80", "#7a5af5", "#8a9a1f", "#d1453b", "#d4a72c"]


def _load_db() -> dict:
    try:
        return json.loads(CLASSES_JSON.read_text())
    except (OSError, ValueError):
        return {"classes": {}}


def _save_db(db: dict):
    VISION.mkdir(parents=True, exist_ok=True)
    tmp = CLASSES_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=1))
    tmp.replace(CLASSES_JSON)


class _Bank:
    """In-memory embedding matrices built from data/vision, rebuilt whenever the classes change."""

    def __init__(self):
        self.version = -1
        self.names: list[str] = []
        self.clip = np.zeros((0, 768), np.float32)
        self.clip_cls = np.zeros(0, int)
        self.clip_det: list[str | None] = []  # detector label each example was taught from (None: any)
        self.face = np.zeros((0, 128), np.float32)
        self.face_cls = np.zeros(0, int)

    def rebuild(self, db: dict):
        names, clip, clip_cls, clip_det, face, face_cls = list(db["classes"]), [], [], [], [], []
        for ci, name in enumerate(names):
            for ex in db["classes"][name]["examples"]:
                p = EXAMPLES / f"{ex['id']}.npz"
                if not p.is_file():
                    continue
                with np.load(p) as d:
                    if "clip" in d.files:
                        clip.append(d["clip"]); clip_cls.append(ci); clip_det.append(ex.get("det"))
                    if "face" in d.files:
                        face.append(d["face"]); face_cls.append(ci)
        self.names = names
        self.clip = np.array(clip, np.float32).reshape(-1, 768)
        self.clip_cls = np.array(clip_cls, int)
        self.clip_det = clip_det
        self.face = np.array(face, np.float32).reshape(-1, 128)
        self.face_cls = np.array(face_cls, int)
        self.version += 1

    @staticmethod
    def _per_class(sims: np.ndarray, cls: np.ndarray, n_cls: int, k: int = 3) -> np.ndarray:
        """Mean of each class's top-k similarities (robust to one stray example)."""
        out = np.full(n_cls, -1.0)
        for c in range(n_cls):
            s = np.sort(sims[cls == c])[::-1][:k]
            if len(s):
                out[c] = s.mean()
        return out

    def rank_clip(self, emb: np.ndarray, det: str | None = None) -> list[tuple[str, float]]:
        """Classes ranked by similarity. With `det`, only examples taught from that kind of detection
        (or from whole images) count, so a "my mug" taught on a cup box doesn't fire on the table under it."""
        if not len(self.clip):
            return []
        kin = _kin(det) if det else None
        keep = np.array([kin is None or d is None or d in kin for d in self.clip_det])
        if not keep.any():
            return []
        per = self._per_class(np.where(keep, self.clip @ emb, -2.0), np.where(keep, self.clip_cls, -1), len(self.names))
        return sorted(((self.names[c], float(v)) for c, v in enumerate(per) if v > -1), key=lambda t: -t[1])

    def rank_face(self, emb: np.ndarray) -> list[tuple[str, float]]:
        if not len(self.face):
            return []
        per = self._per_class(self.face @ emb, self.face_cls, len(self.names), k=1)
        return sorted(((self.names[c], float(v)) for c, v in enumerate(per) if v > -1), key=lambda t: -t[1])


BANK = _Bank()


def _bank() -> _Bank:
    with _DB_LOCK:
        if BANK.version < 0:
            BANK.rebuild(_load_db())
        return BANK


def _changed(db: dict):
    _save_db(db)
    BANK.rebuild(db)


def _add_example(name: str, img: Image.Image, source: str, clip_emb=None, face_emb=None, thumb=True,
                 det: str | None = None) -> dict:
    """Store one example image (thumbnail + embeddings) under a class, creating the class if needed."""
    if clip_emb is None and _CLIP is not None:
        clip_emb = _clip_embed([img])[0]
    if face_emb is None:
        face_emb = FACES.embed_largest(np.asarray(img.convert("RGB")))
    if clip_emb is None and face_emb is None:
        raise HTTPException(409, "Neither CLIP nor a face was available to learn this image from")
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    ex = {"id": uuid.uuid4().hex[:12], "source": source, "face": face_emb is not None, "det": det, "added": time.time()}
    arrays = {k: np.asarray(v, np.float32) for k, v in (("clip", clip_emb), ("face", face_emb)) if v is not None}
    np.savez(EXAMPLES / f"{ex['id']}.npz", **arrays)
    if thumb:
        t = img.convert("RGB")
        t.thumbnail((192, 192))
        t.save(EXAMPLES / f"{ex['id']}.jpg", quality=88)
    return ex


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()[:40]
    if not name:
        raise HTTPException(400, "Give the class a name")
    return name


def _class_entry(db: dict, name: str) -> dict:
    if name not in db["classes"]:
        used = {c["color"] for c in db["classes"].values()}
        color = next((c for c in PALETTE if c not in used), PALETTE[len(db["classes"]) % len(PALETTE)])
        db["classes"][name] = {"color": color, "created": time.time(), "examples": []}
    return db["classes"][name]


def _classes_view(db: dict) -> list[dict]:
    return [{"name": n, "color": c["color"], "count": len(c["examples"]),
             "faces": sum(e.get("face", False) for e in c["examples"]),
             "examples": [{"id": e["id"], "source": e["source"], "face": e.get("face", False),
                           "src": e.get("src") or f"/api/vision/examples/{e['id']}.jpg"} for e in c["examples"][-60:]]}
            for n, c in db["classes"].items()]


# --------------------------------------------------------------------------- #
# Live detection
# --------------------------------------------------------------------------- #
_STREAMS: dict[str, dict] = {}  # per camera view: object tracks (with their class labels), scene label


def _iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


# COCO label -> the everyday classes it is scored against (tv is left out: it also covers TVs, and is only
# de-duplicated against "monitor" boxes)
COCO_TO_EVERYDAY = {"cell phone": ["cell phone"], "bottle": ["bottle", "water bottle"],
                    "cup": ["cup / mug", "drinking glass"], "wine glass": ["drinking glass"], "laptop": ["laptop"],
                    "keyboard": ["keyboard"], "mouse": ["computer mouse"], "remote": ["remote"], "book": ["book"],
                    "backpack": ["backpack"], "handbag": ["handbag"], "scissors": ["scissors"]}
HIDE_BELOW = 0.1  # everyday classes this unreliable on held-out images (keys, shoes, ...) aren't shown
_ROUTES: dict = {}


def _routes(model: str) -> tuple[set, set]:
    """(everyday classes to show, COCO labels to drop) for the chosen COCO model. Each class goes to whichever
    detector scored better on the held-out images (everyday_eval.json); merging both detectors' boxes for the
    same class measured worse than either alone, because their confidence scores aren't comparable."""
    try:
        key = (model, EVERYDAY_EVAL.stat().st_mtime)
        if key in _ROUTES:
            return _ROUTES[key]
        r = json.loads(EVERYDAY_EVAL.read_text())
        ev, co = r["per_class"], r["coco_accurate" if model == "accurate" else "coco_detector"]
    except (OSError, ValueError, KeyError):
        return set(), set()  # no measurements yet: show everything the everyday model finds, nothing dropped
    coco_owns = {c for c, v in co.items() if v is not None and v > ev.get(c, 0.0)}
    show = {c for c, v in ev.items() if v >= HIDE_BELOW and c not in coco_owns}
    drop = {lab for lab, cls in COCO_TO_EVERYDAY.items() if not any(c in coco_owns for c in cls)}
    _ROUTES[key] = (show, drop)
    return show, drop


def _combine(coco: list[dict], everyday: list[dict], model: str) -> list[dict]:
    """The COCO and everyday detectors' boxes, each class taken from the detector that measured better for it.
    Where both still box one object under related names (water bottle / bottle, glass / cup, monitor / tv),
    only the more confident box stays (boosting the other's score instead measured worse)."""
    show, drop = _routes(model)
    out = [dict(d) for d in everyday if not show or d["label"] in show]
    for d in coco:
        if d["label"] in drop:
            continue
        twin = max((e for e in out if e.get("src") == "everyday" and e["label"] in _kin(d["label"])),
                   key=lambda e: _iou(d["box"], e["box"]), default=None)
        if twin is not None and _iou(d["box"], twin["box"]) > 0.5:
            if d["score"] > twin["score"]:
                out[out.index(twin)] = d
            continue
        out.append(d)
    return out


class _Tracker:
    """Steadies the boxes of one camera view across frames, which removes most one-frame false alarms:
    a new object must be seen twice (or once with a high score) before it shows, it survives one missed
    frame, its box is smoothed, and its label is a decaying, score-weighted vote over recent frames."""

    def __init__(self):
        self.tracks: list[dict] = []
        self.next_id = 1

    def update(self, dets: list[dict], min_score: float, now: float) -> list[dict]:
        pairs = sorted(((_iou(t["box"], d["box"]) + (0.2 if d["label"] in _kin(t["label"]) else 0), ti, di)
                        for ti, t in enumerate(self.tracks) for di, d in enumerate(dets)), reverse=True)
        used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if v < 0.35 or ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di)
            t, d = self.tracks[ti], dets[di]
            a = 0.5 if _iou(t["box"], d["box"]) > 0.6 else 0.0  # smooth jitter, follow real motion at once
            t["box"] = [a * o + (1 - a) * n for o, n in zip(t["box"], d["box"])]
            for k in t["votes"]:
                t["votes"][k] *= 0.7
            t["votes"][d["label"]] = t["votes"].get(d["label"], 0) + d["score"]
            t["label"] = max(t["votes"], key=t["votes"].get)
            t["score"] = 0.6 * t["score"] + 0.4 * d["score"]
            t.update(hits=t["hits"] + 1, miss=0, seen=now, src=d.get("src"))
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append({"id": self.next_id, "box": list(d["box"]), "label": d["label"], "score": d["score"],
                                    "votes": {d["label"]: d["score"]}, "hits": 1, "miss": 0, "seen": now,
                                    "src": d.get("src"), "mine": None, "mine_t": 0.0, "mine_label": None})
                self.next_id += 1
        for ti, t in enumerate(self.tracks):
            if ti not in used_t and t["seen"] != now:
                t["miss"] += 1
                t["score"] *= 0.85
        self.tracks = [t for t in self.tracks if t["miss"] <= 2 and now - t["seen"] < 1.0]
        return [{"kind": "object", "label": t["label"], "score": round(float(t["score"]), 4),
                 "box": [round(float(v), 1) for v in t["box"]], "track": t["id"], "src": t["src"],
                 **({"held": True} if t["miss"] else {})}
                for t in self.tracks
                if t["score"] >= min_score and t["miss"] <= 1 and (t["hits"] >= 2 or t["score"] >= min(0.9, min_score + 0.25))]

    def get(self, track_id: int) -> dict | None:
        return next((t for t in self.tracks if t["id"] == track_id), None)


def _read_frame(upload: UploadFile) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(415, "Couldn't read the camera frame")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _label_for(ranked, threshold: float, margin: float = 0.015):
    if not ranked or ranked[0][1] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None  # too close to call between two of your classes
    return {"label": ranked[0][0], "sim": round(ranked[0][1], 3)}


@router.post("/detect")
def detect(frame: UploadFile = File(...), stream: str = Form("default"), min_score: float = Form(0.5),
           objects: bool = Form(True), faces: bool = Form(True), mine: bool = Form(True),
           threshold: float = Form(0.8), model: str = Form("fast"), everyday: bool = Form(True),
           steady: bool = Form(True)):
    t0 = time.time()
    img = _read_frame(frame)
    rgb = np.asarray(img)
    st = _STREAMS.setdefault(stream[:40], {"tracker": _Tracker(), "scene": None, "scene_t": 0.0, "bank": -1})
    bank = _bank()
    if st["bank"] != bank.version:  # classes changed: forget cached labels
        for tr in st["tracker"].tracks:
            tr.update(mine=None, mine_t=0.0, mine_label=None)
        st.update(scene=None, scene_t=0.0, bank=bank.version)
    timings = {}
    coco = DETECTORS.get(model, DETECTOR)
    floor = max(0.2, min_score * 0.7) if steady else min_score  # a little below the cut, so tracks ride out dips

    found = []
    if objects:
        t = time.time()
        objs = coco(rgb, floor)
        if everyday and DETECTORS["everyday"].weights_downloaded():
            objs = _combine(objs, DETECTORS["everyday"](rgb, floor), coco.kind)
        timings["objects"] = time.time() - t
        if steady:
            found += st["tracker"].update(objs, min_score, time.time())
        else:
            found += [d for d in objs if d["score"] >= min_score]
    if faces and FACES.available():
        t = time.time()
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        rows = FACES.detect(bgr)
        for row in rows:
            if row[14] < min_score:
                continue
            d = {"kind": "face", "label": "face", "score": float(row[14]), "box": [float(v) for v in row[:4]],
                 "landmarks": [round(float(v), 1) for v in row[4:14]]}
            if mine and len(bank.face):
                emb = FACES.embed(bgr, row)
                if emb is not None:
                    d["mine"] = _label_for(bank.rank_face(emb), SFACE_SAME, margin=0.0)
            found.append(d)
        timings["faces"] = time.time() - t

    # Your classes on objects (CLIP). A tracked object keeps its label for a while, so only new or stale
    # objects are embedded (at most 4 per frame) and the video stays smooth.
    now = time.time()
    if mine and len(bank.clip) and _CLIP is not None:
        t = time.time()
        todo = []
        for d in found:
            if d["kind"] != "object":
                continue
            tr = st["tracker"].get(d["track"]) if "track" in d else None
            if tr and tr["mine_label"] in _kin(d["label"]) and now - tr["mine_t"] < 1.5:
                d["mine"] = tr["mine"]
            else:
                todo.append((d, tr))
        todo.sort(key=lambda p: -p[0]["box"][2] * p[0]["box"][3])
        crops = [_square_crop(img, d["box"]) for d, _ in todo[:4]]
        do_scene = now - st["scene_t"] > 1.0
        if do_scene:
            crops.append(img)
        if crops:
            embs = _clip_embed(crops)
            for (d, tr), e in zip(todo[:4], embs):
                d["mine"] = _label_for(bank.rank_clip(e, d["label"]), threshold)
                if tr:
                    tr.update(mine=d["mine"], mine_t=now, mine_label=d["label"])
            if do_scene:
                st["scene"], st["scene_t"] = _label_for(bank.rank_clip(embs[-1]), threshold), now
        for d, _ in todo[4:]:
            d["pending"] = True
        timings["mine"] = time.time() - t
    elif not mine or not len(bank.clip):
        st["scene"] = None

    found.sort(key=lambda d: -d["score"])
    return {"width": img.width, "height": img.height, "detections": found, "scene": st["scene"],
            "ms": round((time.time() - t0) * 1000), "timings": {k: round(v * 1000) for k, v in timings.items()},
            "device": str(coco.device) if coco.device is not None else None}


def _everyday_info() -> dict | None:
    if not EVERYDAY.is_file():
        return None
    info = {"ready": True}
    try:
        ev = json.loads(EVERYDAY_EVAL.read_text())
        info.update(map50=round(ev["map50"], 3), classes=list(ev["per_class"]), held_out=ev.get("held_out_images"),
                    hidden=sorted(c for c, v in ev["per_class"].items() if v < HIDE_BELOW))
    except (OSError, ValueError, KeyError):
        pass
    return info


@router.get("/status")
def status():
    db = _load_db()
    sets = [{"id": s["id"], "label": s["label"], "role": s["role"], "n": s.get("n"),
             "run": r.get("name") or f"Run #{r['id']}", "run_id": r["id"]}
            for r in store.list_runs() for s in r["sets"]]
    return {"detector_downloaded": DETECTOR.weights_downloaded(), "faces": FACES.available(),
            "accurate_downloaded": DETECTORS["accurate"].weights_downloaded(), "everyday": _everyday_info(),
            "face_id": SFACE.is_file(), "clip": _CLIP is not None,
            "benchmarks": [b for b in bm.status() if b["kid"]],
            "classes": _classes_view(db), "sets": sets}


# --------------------------------------------------------------------------- #
# Inspect one detection against the training data
# --------------------------------------------------------------------------- #
def _parse_box(box: str, img: Image.Image) -> list[float]:
    try:
        x, y, w, h = (float(v) for v in box.split(","))
    except ValueError:
        raise HTTPException(400, "Bad box")
    if w < 2 or h < 2:
        return [0.0, 0.0, float(img.width), float(img.height)]
    return [x, y, w, h]


@router.post("/inspect")
def inspect(frame: UploadFile = File(...), box: str = Form(""), kind: str = Form("object"), label: str = Form("")):
    img = _read_frame(frame)
    b = _parse_box(box, img)
    crop = _square_crop(img, b)
    out = {"benchmarks": {}, "sets": [], "classes": [], "faces_in_crop": 0}

    if kind == "face":
        # Closest benchmark training faces, scored exactly like the Compare page does
        fc = _face_crop(img, b).resize((bm.RES, bm.RES), Image.BICUBIC)
        import torch
        arr = np.asarray(fc, dtype=np.float32) / 255.0
        feat = _INCEPTION(torch.from_numpy(arr).permute(2, 0, 1)[None])[0].astype(np.float64)
        out["benchmarks"] = bm.single_image(feat)

    bank = _bank()
    emb = _clip_embed([crop])[0] if _CLIP is not None else None
    if emb is not None:
        out["classes"] = [{"label": n, "sim": round(s, 3)} for n, s in bank.rank_clip(emb, label or None)[:6]]
        # Closest images among every recorded image set (their CLIP embeddings are stored with the run)
        hits = []
        for r in store.list_runs():
            for s in r["sets"]:
                C = store.load_clip(s["id"])
                if C is None or not len(C):
                    continue
                sims = C.astype(np.float32) @ emb
                top = np.argsort(sims)[::-1][:4]
                hits += [(float(sims[i]), s["id"], s["label"], r.get("name") or f"Run #{r['id']}", r["id"], int(i))
                         for i in top]
        hits.sort(reverse=True)
        out["sets"] = [{"sim": round(v, 3), "set_id": sid, "label": lab, "run": run, "run_id": rid, "index": i}
                       for v, sid, lab, run, rid, i in hits[:8]]
    if kind == "face":
        fe = _face_at(img, b)
        if fe is not None:
            out["face_classes"] = [{"label": n, "sim": round(s, 3)} for n, s in bank.rank_face(fe)[:6]]
    return out


# --------------------------------------------------------------------------- #
# Teaching: add examples to your classes
# --------------------------------------------------------------------------- #
@router.post("/classes/teach")
def teach(name: str = Form(...), frame: UploadFile = File(...), box: str = Form(""), kind: str = Form("object"),
          label: str = Form("")):
    """Add a camera snapshot (or one detection in it) as an example of a class."""
    name = _clean_name(name)
    img = _read_frame(frame)
    b = _parse_box(box, img)
    whole = b == [0.0, 0.0, float(img.width), float(img.height)]
    crop = img if whole else _square_crop(img, b, pad=0.35 if kind == "face" else 0.1)
    with _DB_LOCK:
        db = _load_db()
        face_emb = _face_at(img, b) if kind == "face" else None
        ex = _add_example(name, crop, f"camera: {label}" if label and not whole else "camera",
                          face_emb=face_emb, det=None if whole else (label or None))
        _class_entry(db, name)["examples"].append(ex)
        _changed(db)
    return {"classes": _classes_view(db), "added": ex}


@router.post("/classes/upload")
def teach_upload(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = _clean_name(name)
    added, failed = [], []
    for f in files:
        buf = io.BytesIO(f.file.read())
        buf.name = f.filename or ""
        try:
            img = ft.open_image(buf).convert("RGB")
        except Exception:
            failed.append(f.filename)
            continue
        img.thumbnail((1024, 1024))
        added.append(_add_example(name, img, f"upload: {f.filename}"))
    with _DB_LOCK:
        db = _load_db()
        _class_entry(db, name)["examples"] += added
        _changed(db)
    return {"classes": _classes_view(db), "added": len(added), "failed": failed}


class ImportSet(BaseModel):
    name: str
    set_id: int
    limit: int = 200


@router.post("/classes/import_set")
def teach_from_set(req: ImportSet):
    """Use an image set recorded in History as training examples (reuses its stored CLIP embeddings)."""
    name = _clean_name(req.name)
    files = store.get_set_files(req.set_id)
    if not files:
        raise HTTPException(404, "Image set not found")
    C = store.load_clip(req.set_id)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(files), min(max(1, req.limit), len(files)), replace=False))
    added = []
    for i in idx:
        p = Path(files[i])
        if not p.is_file():
            continue
        img = ft.open_image(p).convert("RGB")
        ex = _add_example(name, img, f"set {req.set_id} #{i}",
                          clip_emb=C[i] if C is not None and len(C) == len(files) else None, thumb=False)
        ex["src"] = f"/api/sets/{req.set_id}/image/{int(i)}?size=192"
        added.append(ex)
    if not added:
        raise HTTPException(410, "None of that set's images are on disk any more")
    with _DB_LOCK:
        db = _load_db()
        _class_entry(db, name)["examples"] += added
        _changed(db)
    return {"classes": _classes_view(db), "added": len(added)}


@router.delete("/classes/{name}")
def delete_class(name: str):
    with _DB_LOCK:
        db = _load_db()
        c = db["classes"].pop(name, None)
        if c is None:
            raise HTTPException(404, "No such class")
        for e in c["examples"]:
            for ext in ("npz", "jpg"):
                (EXAMPLES / f"{e['id']}.{ext}").unlink(missing_ok=True)
        _changed(db)
    return {"classes": _classes_view(db)}


@router.delete("/examples/{ex_id}")
def delete_example(ex_id: str):
    with _DB_LOCK:
        db = _load_db()
        for name, c in list(db["classes"].items()):
            keep = [e for e in c["examples"] if e["id"] != ex_id]
            if len(keep) != len(c["examples"]):
                c["examples"] = keep
                if not keep:
                    del db["classes"][name]
                for ext in ("npz", "jpg"):
                    (EXAMPLES / f"{ex_id}.{ext}").unlink(missing_ok=True)
                _changed(db)
                return {"classes": _classes_view(db)}
    raise HTTPException(404, "No such example")


@router.get("/examples/{ex_id}.jpg")
def example_image(ex_id: str):
    p = EXAMPLES / f"{ex_id}.jpg"
    if not re.fullmatch(r"[0-9a-f]{12}", ex_id) or not p.is_file():
        raise HTTPException(404, "Example not found")
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


# --------------------------------------------------------------------------- #
# Network cameras (RTSP / HTTP / MJPEG URLs), read on the server with OpenCV
# --------------------------------------------------------------------------- #
class _Remote:
    def __init__(self):
        self.lock = threading.Lock()
        self.url = None
        self.jpeg = None
        self.error = None
        self.last_req = 0.0
        self.gen = 0

    def start(self, url: str):
        with self.lock:
            self.gen += 1
            self.url, self.jpeg, self.error, self.last_req = url, None, None, time.time()
            threading.Thread(target=self._run, args=(self.gen, url), daemon=True).start()

    def stop(self):
        with self.lock:
            self.gen += 1
            self.url = self.jpeg = None

    def _run(self, gen: int, url: str):
        import cv2
        src = int(url) if url.isdigit() else url
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.error = f"Couldn't open {url}"
            return
        try:
            while gen == self.gen and time.time() - self.last_req < 30:  # stop when nobody is watching
                ok, frame = cap.read()
                if not ok:
                    self.error = "The camera stopped sending frames"
                    break
                h, w = frame.shape[:2]
                if max(h, w) > MAX_SIDE:
                    s = MAX_SIDE / max(h, w)
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.jpeg, self.error = buf.tobytes(), None
        finally:
            cap.release()
            if gen == self.gen:
                self.url = None


REMOTE = _Remote()


class RemoteReq(BaseModel):
    url: str


@router.post("/remote")
def remote_start(req: RemoteReq):
    url = req.url.strip()
    if not (url.isdigit() or re.match(r"^(rtsp|rtsps|rtmp|http|https|udp|tcp)://", url, re.I)):
        raise HTTPException(400, "Use an rtsp://, http(s):// or similar stream URL")
    REMOTE.start(url)
    return {"ok": True}


@router.delete("/remote")
def remote_stop():
    REMOTE.stop()
    return {"ok": True}


@router.get("/remote/frame")
def remote_frame():
    REMOTE.last_req = time.time()
    if REMOTE.jpeg is None:
        if REMOTE.error or REMOTE.url is None:
            raise HTTPException(502, REMOTE.error or "The network camera isn't connected")
        return Response(status_code=204)
    return Response(REMOTE.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

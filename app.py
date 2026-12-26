#!/usr/bin/env python3
"""
FID Lab - local web app for evaluating GAN / diffusion outputs.

  .venv/bin/python app.py            # then open http://127.0.0.1:8765

Features: run new FID/KID/CMMD evaluations, browse every recorded image set,
track scores across runs, compare any two images statistically, and recognise
objects and faces live from any camera (vision.py).
"""
from __future__ import annotations

import io
import json
import re
import shutil
import threading
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from scipy.ndimage import uniform_filter

import aidetect
import benchmarks as bm
import fid_tester as ft
import store
import vision

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="FID Lab")


@app.middleware("http")
async def _no_stale_ui(request, call_next):
    """The Mac app's web view caches aggressively; always revalidate so UI updates show up."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
store.init()
UPLOADS = store.DATA / "uploads"
SINGLES = UPLOADS / "singles"
SETS_DIR = UPLOADS / "sets"
SINGLES.mkdir(parents=True, exist_ok=True)
SETS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Shared Inception / CLIP models (loaded lazily, one forward pass at a time)
# --------------------------------------------------------------------------- #
# One forward pass on the GPU at a time across every model (Inception, CLIP, the camera detector):
# PyTorch's Metal backend aborts the process when two threads submit work concurrently.
GPU_LOCK = threading.Lock()


class _LockedExtractor:
    def __init__(self, factory):
        self._factory = factory
        self._init_lock = threading.Lock()
        self._run_lock = GPU_LOCK
        self._inner = None

    def _get(self):
        with self._init_lock:
            if self._inner is None:
                with GPU_LOCK:  # moving weights to the GPU counts as GPU work too
                    self._inner = self._factory(ft.pick_device(None))
        return self._inner

    @property
    def backend(self):
        return self._get().backend

    def __call__(self, batch):
        inner = self._get()
        with self._run_lock:
            return inner(batch)


EXTRACTOR = _LockedExtractor(ft.InceptionFeatures)
CLIP = _LockedExtractor(ft.ClipFeatures) if ft.clip_available() else None  # CMMD needs `transformers`


def image_features(img: Image.Image) -> np.ndarray:
    import torch
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return EXTRACTOR(torch.from_numpy(arr).permute(2, 0, 1)[None])[0].astype(np.float64)


# --------------------------------------------------------------------------- #
# Evaluation jobs
# --------------------------------------------------------------------------- #
JOBS: dict[str, dict] = {}


class RunRequest(BaseModel):
    name: str | None = None
    real: str
    fakes: list[str]
    resize: int | None = None
    limit: int | None = None
    kid: bool = True
    cmmd: bool = True


def _run_job(job: dict, req: RunRequest):
    try:
        folders = [Path(req.real).expanduser().resolve()] + [Path(f).expanduser().resolve() for f in req.fakes]
        do_cmmd = req.cmmd and CLIP is not None
        share = 0.55 if do_cmmd else 0.85  # progress fraction for Inception; CLIP gets 0.30, benchmarks 0.15
        extracted = []
        for k, folder in enumerate(folders):
            job.update(state="running", message=f"Extracting features: {folder.name} ({k + 1}/{len(folders)})")

            def progress(done, total, k=k):
                job["progress"] = share * (k + done / total) / len(folders)

            feats = ft.extract_features(folder, EXTRACTOR, 50, req.resize, req.limit, 0, progress=progress)
            extracted.append((folder, ft.list_images(folder, req.limit), feats))

        clips = [None] * len(folders)
        if do_cmmd:
            for k, (folder, files, _) in enumerate(extracted):
                job["message"] = f"CLIP embeddings for CMMD: {folder.name} ({k + 1}/{len(folders)})"

                def progress(done, total, k=k):
                    job["progress"] = share + 0.30 * (k + done / total) / len(folders)

                clips[k] = ft.extract_clip_features(files, CLIP, progress=progress, desc=folder.name)

        job["message"] = "Computing FID / KID / CMMD" if do_cmmd else "Computing FID / KID"
        real_dir, real_files, real_feats = extracted[0]
        mu_r, sig_r = ft.feature_stats(real_feats)
        sets = [{"role": "real", "path": str(real_dir), "files": real_files, "feats": real_feats, "clip": clips[0]}]
        for (folder, files, feats), emb in zip(extracted[1:], clips[1:]):
            row = {"role": "fake", "path": str(folder), "files": files, "feats": feats, "clip": emb,
                   "fid": ft.frechet_distance(mu_r, sig_r, *ft.feature_stats(feats))}
            if req.kid:
                # Subsets of half the smaller set (max 1000) so the std reflects real sampling spread
                m = max(2, min(1000, min(len(real_feats), len(feats)) // 2))
                row["kid_mean"], row["kid_std"] = ft.kernel_inception_distance(real_feats, feats, subset_size=m)
            if emb is not None:
                row["cmmd"] = ft.cmmd(clips[0], emb)
            sets.append(row)
        run_id = store.save_run(req.name or None, EXTRACTOR.backend, req.resize, req.limit, sets)
        job["run_id"] = run_id
        if bm.ready_refs():
            job["message"] = "Scoring every image against FFHQ and CelebA-HQ"
            with _SCORING_LOCK:
                bm.score_run(run_id, EXTRACTOR, clip=CLIP if do_cmmd else None,
                             progress=lambda f: job.update(progress=0.85 + 0.15 * f))
        job.update(state="done", progress=1.0, message="Done")
    except Exception as e:  # surfaced to the UI
        job.update(state="error", message=f"{type(e).__name__}: {e}")


@app.post("/api/runs")
def start_run(req: RunRequest):
    if not req.fakes:
        raise HTTPException(400, "Add at least one generated-image folder")
    for p in [req.real, *req.fakes]:
        if not Path(p).expanduser().is_dir():
            raise HTTPException(400, f"Not a folder: {p}")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"state": "queued", "message": "Loading Inception model", "progress": 0.0, "run_id": None}
    threading.Thread(target=_run_job, args=(JOBS[job_id], req), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


# --------------------------------------------------------------------------- #
# History & browsing
# --------------------------------------------------------------------------- #
@app.get("/api/runs")
def list_runs():
    return store.list_runs()


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return run


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: int):
    _PCA_CACHE.pop(run_id, None)
    run = store.get_run(run_id)
    if run is None or not store.delete_run(run_id):
        raise HTTPException(404, "Run not found")
    # Remove uploaded image sets that no remaining run uses (never touches user folders)
    still_used = {s["path"] for r in store.list_runs() for s in r["sets"]}
    for s in run["sets"]:
        p = Path(s["path"])
        if p.is_relative_to(SETS_DIR) and s["path"] not in still_used and p.is_dir():
            shutil.rmtree(p)
            if p.parent != SETS_DIR and not any(p.parent.iterdir()):
                p.parent.rmdir()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Uploads: every image is decoded once (any format) and stored as lossless PNG
# --------------------------------------------------------------------------- #
def _decode_upload(f: UploadFile) -> Image.Image:
    buf = io.BytesIO(f.file.read())
    buf.name = f.filename or ""  # open_image uses the extension to detect camera RAW files
    try:
        return ft.open_image(buf)
    except UnidentifiedImageError:
        raise ValueError("not a recognised image format, or the file is damaged")
    except Exception as e:
        raise ValueError(str(e) or type(e).__name__)


@app.post("/api/upload/image")
def upload_image(file: UploadFile = File(...)):
    try:
        img = _decode_upload(file)
    except ValueError as e:
        raise HTTPException(415, f"Can't read {file.filename}: {e}")
    uid = uuid.uuid4().hex[:12]
    img.save(SINGLES / f"{uid}.png")
    return {"ref": f"u:{uid}", "name": file.filename, "width": img.width, "height": img.height}


@app.get("/api/uploads/{uid}/image")
def uploaded_image(uid: str, size: int = 0):
    if not re.fullmatch(r"[0-9a-f]{12}", uid) or not (SINGLES / f"{uid}.png").is_file():
        raise HTTPException(404, "Upload not found")
    return _image_response(SINGLES / f"{uid}.png", size)


@app.post("/api/upload/set")
def upload_set(token: str = Form(...), label: str = Form(...), files: list[UploadFile] = File(...)):
    """Append a batch of images to an uploaded set. Call repeatedly with the same token + label."""
    if not re.fullmatch(r"[0-9a-f]{8,32}", token):
        raise HTTPException(400, "Bad upload token")
    clean = re.sub(r"[^\w.-]+", "_", label).strip("._") or "images"
    folder = SETS_DIR / token / clean
    folder.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in folder.iterdir())
    saved, failed = 0, []
    for f in files:
        try:
            img = _decode_upload(f)
        except ValueError:
            failed.append(f.filename)
            continue
        stem = re.sub(r"[^\w.-]+", "_", Path(f.filename or "image").stem)[:60]
        img.save(folder / f"{n:06d}_{stem}.png")
        n += 1
        saved += 1
    return {"folder": str(folder), "label": clean, "saved": saved, "total": n, "failed": failed}


def _set_file(set_id: int, index: int) -> Path:
    files = store.get_set_files(set_id)
    if files is None or not 0 <= index < len(files):
        raise HTTPException(404, "Image not found")
    path = Path(files[index])
    if not path.is_file():
        raise HTTPException(410, f"File no longer on disk: {path}")
    return path


@app.get("/api/sets/{set_id}/files")
def set_files(set_id: int, offset: int = 0, limit: int = 60):
    files = store.get_set_files(set_id)
    if files is None:
        raise HTTPException(404, "Set not found")
    return {"total": len(files),
            "items": [{"index": i, "name": Path(f).name} for i, f in enumerate(files[offset:offset + limit], offset)]}


@app.get("/api/sets/{set_id}/image/{index}")
def set_image(set_id: int, index: int, size: int = 0):
    return _image_response(_set_file(set_id, index), size)


_BROWSER_SAFE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".bmp"}


def _image_response(path: Path, size: int):
    if size <= 0 and path.suffix.lower() in _BROWSER_SAFE:
        return FileResponse(path)
    img = ft.open_image(path)
    if size > 0:
        img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


# --------------------------------------------------------------------------- #
# PCA map of a run's feature space
# --------------------------------------------------------------------------- #
_PCA_CACHE: dict[int, dict] = {}


def _pca(run_id: int, per_set: int = 400) -> dict:
    if run_id in _PCA_CACHE:
        return _PCA_CACHE[run_id]
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    rng = np.random.default_rng(0)
    chunks = []
    for s in run["sets"]:
        f = store.load_feats(s["id"])
        idx = np.sort(rng.choice(len(f), min(per_set, len(f)), replace=False))
        chunks.append((s, idx, f[idx].astype(np.float64)))
    X = np.concatenate([c for _, _, c in chunks])
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    P = Vt[:2]
    result = {
        "mu": mu, "P": P,
        "explained": (S[:2] ** 2 / (S ** 2).sum()).round(4).tolist(),
        "sets": [{"id": s["id"], "label": s["label"], "role": s["role"],
                  "points": [[round(float(x), 3), round(float(y), 3), int(i)]
                             for (x, y), i in zip((c - mu) @ P.T, idx)]}
                 for s, idx, c in chunks],
    }
    _PCA_CACHE[run_id] = result
    return result


@app.get("/api/runs/{run_id}/pca")
def run_pca(run_id: int):
    p = _pca(run_id)
    return {"explained": p["explained"], "sets": p["sets"]}


# --------------------------------------------------------------------------- #
# Two-image comparison
# --------------------------------------------------------------------------- #
def _ssim(x: np.ndarray, y: np.ndarray, win: int = 7) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = uniform_filter(x, win), uniform_filter(y, win)
    sxx = uniform_filter(x * x, win) - mx * mx
    syy = uniform_filter(y * y, win) - my * my
    sxy = uniform_filter(x * y, win) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def _load_image(upload: UploadFile | None, ref: str | None) -> tuple[Image.Image, dict]:
    if upload is not None and upload.filename:
        try:
            return _decode_upload(upload), {"name": upload.filename}
        except ValueError as e:
            raise HTTPException(415, f"Can't read {upload.filename}: {e}")
    if ref and ref.startswith("u:"):
        uid = ref[2:]
        path = SINGLES / f"{uid}.png"
        if not re.fullmatch(r"[0-9a-f]{12}", uid) or not path.is_file():
            raise HTTPException(404, "Uploaded image not found; please upload it again")
        return ft.open_image(path), {"name": "uploaded image", "upload": uid}
    if ref:
        try:
            set_id, index = (int(v) for v in ref.split(":"))
        except ValueError:
            raise HTTPException(400, f"Bad image reference {ref!r}")
        path = _set_file(set_id, index)
        return ft.open_image(path), {"name": path.name, "set_id": set_id, "index": index}
    raise HTTPException(400, "Both image A and image B are required")


def _bench_feature(img: Image.Image) -> np.ndarray:
    """Features at the benchmarks' 256x256 resolution."""
    return image_features(img if img.size == (bm.RES, bm.RES) else img.resize((bm.RES, bm.RES), Image.BICUBIC))


@app.post("/api/compare")
def compare(a_file: UploadFile | None = File(None), b_file: UploadFile | None = File(None),
            a_ref: str | None = Form(None), b_ref: str | None = Form(None),
            run_id: int | None = Form(None)):
    img_a, meta_a = _load_image(a_file, a_ref)
    img_b, meta_b = _load_image(b_file, b_ref)
    fa, fb = image_features(img_a), image_features(img_b)

    # Pixel-level statistics on a common 256x256 grid
    A = np.asarray(img_a.resize((256, 256), Image.BICUBIC), dtype=np.float64) / 255
    B = np.asarray(img_b.resize((256, 256), Image.BICUBIC), dtype=np.float64) / 255
    gray = lambda m: m @ np.array([0.299, 0.587, 0.114])
    bins = 32
    hist = {}
    overlap = []
    for c, name in enumerate("rgb"):
        ha = np.histogram(A[..., c], bins=bins, range=(0, 1))[0] / A[..., c].size
        hb = np.histogram(B[..., c], bins=bins, range=(0, 1))[0] / B[..., c].size
        hist[name] = {"a": ha.round(5).tolist(), "b": hb.round(5).tolist()}
        overlap.append(np.minimum(ha, hb).sum())
    mse = float(((A - B) ** 2).mean())

    cos = float(fa @ fb / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
    result = {
        "a": meta_a, "b": meta_b,
        "metrics": {
            "feature_cosine": cos,
            "feature_pearson": float(np.corrcoef(fa, fb)[0, 1]),
            "feature_l2": float(np.linalg.norm(fa - fb)),
            "ssim": _ssim(gray(A), gray(B)),
            "hist_overlap": float(np.mean(overlap)),
            "psnr": float(10 * np.log10(1 / mse)) if mse > 0 else None,
        },
        "features": {"a": fa.round(4).tolist(), "b": fb.round(4).tolist()},
        "bench": {"a": bm.single_image(_bench_feature(img_a)), "b": bm.single_image(_bench_feature(img_b))},
        "histograms": hist,
    }

    if run_id:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "Run not found")
        # Where does this pair sit among random pairs of *real* images?
        real = next(s for s in run["sets"] if s["role"] == "real")
        rf = store.load_feats(real["id"]).astype(np.float64)
        if len(rf) >= 2:
            rng = np.random.default_rng(0)
            i = rng.integers(0, len(rf), 3000)
            j = (i + rng.integers(1, len(rf), 3000)) % len(rf)
            norms = np.linalg.norm(rf, axis=1) + 1e-12
            sims = np.einsum("ij,ij->i", rf[i], rf[j]) / (norms[i] * norms[j])
            counts, edges = np.histogram(sims, bins=40)
            result["reference"] = {
                "set_label": real["label"],
                "percentile": float((sims < cos).mean() * 100),
                "counts": counts.tolist(),
                "edges": edges.round(4).tolist(),
            }
        p = _pca(run_id)
        result["pca"] = {"run_id": run_id, "explained": p["explained"], "sets": p["sets"],
                         "a": ((fa - p["mu"]) @ p["P"].T).round(3).tolist(),
                         "b": ((fb - p["mu"]) @ p["P"].T).round(3).tolist()}
    return result


# --------------------------------------------------------------------------- #
# Benchmarks: FFHQ and CelebA-HQ
# --------------------------------------------------------------------------- #
_SCORING_LOCK = threading.Lock()
BENCH_JOB: dict = {"state": "idle", "message": "", "progress": 0.0}


def _unscored_runs() -> list[int]:
    return [r["id"] for r in store.list_runs() if bm.run_needs_scoring(r, clip_ok=CLIP is not None)]


def _backfill(job: dict | None = None):
    """Score every run that is missing scores for a ready benchmark."""
    todo = _unscored_runs()
    for k, run_id in enumerate(todo):
        if job is not None:
            job["message"] = f"Scoring existing runs against the benchmarks ({k + 1}/{len(todo)})"
        with _SCORING_LOCK:
            bm.score_run(run_id, EXTRACTOR, clip=CLIP, log=lambda m: None)


def _bench_setup_job():
    job = BENCH_JOB
    try:
        job.update(state="running", progress=0.0, message="Downloading FFHQ statistics")
        bm.setup_ffhq(log=lambda m: job.update(message=m))
        for key, spec in bm.BENCHMARKS.items():
            bm.setup_extras(key, EXTRACTOR, CLIP, log=lambda m: job.update(message=m),
                            progress=lambda d, t, n=spec["name"]: job.update(
                                progress=d / t, message=f"Building {n} references: {d:,} / {t:,} images"))
        bm.load.cache_clear()
        _backfill(job)
        job.update(state="done", progress=1.0, message="Benchmarks ready")
    except Exception as e:
        job.update(state="error", message=f"{type(e).__name__}: {e}")


@app.get("/api/busy")
def busy():
    """Used by the Mac app to warn before quitting while work is running."""
    running = [j["message"] for j in JOBS.values() if j["state"] in ("queued", "running")]
    if BENCH_JOB["state"] == "running":
        running.append(BENCH_JOB["message"])
    return {"busy": bool(running), "jobs": running}


def _bench_job_view() -> dict:
    """The setup job, or a build started from the command line if one is running."""
    other = bm.build_in_progress()
    if BENCH_JOB["state"] != "running" and other:
        frac = other["done"] / other["total"] if other.get("total") else 0.0
        return {"state": "running", "progress": frac,
                "message": f"Building {other.get('name', 'benchmark')} references (command line): "
                           f"{other['done']:,} / {other.get('total', 0):,} images"}
    return BENCH_JOB


@app.get("/api/benchmarks")
def benchmarks_status():
    return {"benchmarks": bm.status(), "job": _bench_job_view()}


@app.post("/api/benchmarks/setup")
def benchmarks_setup():
    if bm.build_in_progress():
        return _bench_job_view()
    if BENCH_JOB["state"] != "running":
        BENCH_JOB.update(state="running", progress=0.0, message="Starting")
        threading.Thread(target=_bench_setup_job, daemon=True).start()
    return BENCH_JOB


@app.post("/api/runs/{run_id}/benchmarks")
def rescore_run(run_id: int):
    if store.get_run(run_id) is None:
        raise HTTPException(404, "Run not found")
    if not bm.ready_refs():
        raise HTTPException(409, "Set up the benchmarks first")
    job_id = uuid.uuid4().hex[:10]
    job = JOBS[job_id] = {"state": "running", "message": "Scoring against benchmarks", "progress": 0.0, "run_id": run_id}

    def work():
        try:
            with _SCORING_LOCK:
                bm.score_run(run_id, EXTRACTOR, clip=CLIP, progress=lambda f: job.update(progress=f))
            job.update(state="done", progress=1.0, message="Done")
        except Exception as e:
            job.update(state="error", message=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/runs/{run_id}/bench_images")
def run_bench_images(run_id: int, per_set: int = 1500):
    """Per-image benchmark scores for every set, plus the closest benchmark matches."""
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    rng = np.random.default_rng(0)
    out_sets, close, atypical = [], [], []
    for s in run["sets"]:
        sc = store.load_image_scores(s["id"])
        if not sc:
            continue
        n = len(next(iter(sc.values())))
        col = lambda k: sc[k].astype(np.float64) if k in sc else np.full(n, np.nan)
        ffhq, celeb = col("ffhq_ratio"), col("celebahq_ratio")
        # closest match over every benchmark that has per-image features
        nn_keys = [b for b in bm.BENCHMARKS if f"{b}_nn_sim" in sc]
        sims = np.stack([col(f"{b}_nn_sim") for b in nn_keys]) if nn_keys else np.full((1, n), np.nan)
        which = np.argmax(np.nan_to_num(sims, nan=-np.inf), axis=0)
        nn_sim = sims[which, np.arange(n)]
        nn = np.stack([col(f"{b}_nn") for b in nn_keys])[which, np.arange(n)] if nn_keys else np.full(n, np.nan)
        show = np.arange(n) if n <= per_set else np.sort(rng.choice(n, per_set, replace=False))
        num = lambda v, d=3: None if np.isnan(v) else round(float(v), d)
        out_sets.append({"id": s["id"], "label": s["label"], "role": s["role"],
                         "points": [[num(ffhq[i]), num(celeb[i]), int(i)] for i in show]})
        if s["role"] == "fake":
            for i in range(n):
                if not np.isnan(nn_sim[i]):
                    close.append((float(nn_sim[i]), s["id"], s["label"], i, int(nn[i]), nn_keys[which[i]]))
                vals = [v for v in (ffhq[i], celeb[i]) if not np.isnan(v)]
                if vals:
                    atypical.append((float(np.mean(vals)), s["id"], s["label"], i))
    close.sort(reverse=True)
    atypical.sort(reverse=True)
    return {
        "benchmarks": [b for b in bm.status() if b["ready"]],
        "sets": out_sets,
        "closest": [{"sim": round(v, 4), "set_id": sid, "label": lab, "index": i, "nn": j, "bench": b,
                     "bench_name": bm.BENCHMARKS[b]["name"]} for v, sid, lab, i, j, b in close[:12]],
        "atypical": [{"ratio": round(v, 3), "set_id": sid, "label": lab, "index": i} for v, sid, lab, i in atypical[:12]],
    }


@app.get("/api/sets/{set_id}/image_scores/{index}")
def image_scores(set_id: int, index: int):
    sc = store.load_image_scores(set_id)
    out = {}
    for b in bm.BENCHMARKS:
        if f"{b}_ratio" in sc and index < len(sc[f"{b}_ratio"]):
            out[b] = {"name": bm.BENCHMARKS[b]["name"], "ratio": float(sc[f"{b}_ratio"][index])}
            if f"{b}_pct" in sc:
                out[b].update(pct=float(sc[f"{b}_pct"][index]), nn=int(sc[f"{b}_nn"][index]),
                              nn_sim=float(sc[f"{b}_nn_sim"][index]))
    return out


@app.get("/api/benchmarks/{key}/image/{index}")
def benchmark_image(key: str, index: int):
    if key not in bm.BENCHMARKS:
        raise HTTPException(404, "Unknown benchmark")
    p = bm.thumbs_dir(key) / f"{index:05d}.jpg"
    if not p.is_file():
        raise HTTPException(404, f"{bm.BENCHMARKS[key]['name']} image not found")
    return FileResponse(p, headers={"Cache-Control": "max-age=86400"})


@app.on_event("startup")
def _startup_backfill():
    if bm.ready_refs():
        threading.Thread(target=_backfill, daemon=True).start()


# ---------- Results from the command-line tools (tools/*.py) ----------
REF_SETS = store.DATA / "reference_sets"
FACE_FMR = store.DATA / "face_fmr"


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _bench_row(collection: str, model: str, e: dict, src: dict) -> dict:
    flat = "fid_10k" in e  # kaikaiyao scores are vs FFHQ only, stored flat
    return {"collection": collection, "model": model, "n": e.get("n"),
            "family": e.get("family") or (src.get("family") if isinstance(src, dict) else None),
            "note": src.get("note") if isinstance(src, dict) else (src if isinstance(src, str) else None),
            "ffhq": e if flat else e.get("ffhq"), "celebahq": e.get("celebahq"),
            "baseline": None if e.get("family", src.get("family") if isinstance(src, dict) else None) == "real"
            else e.get("baseline_real") or e.get("bitmind_real"),
            "fid_reported": e.get("fid_reported"), "fid_dgm_eval": e.get("fid_dgm_eval"),
            "copy_flag_rate": e.get("copy_flag_rate")}


@app.get("/api/results")
def tool_results():
    """Benchmarks of reference sets, perturbation tests and the face false-match test, as written by tools/*.py."""
    collections, rows = [], []
    for d in sorted(p for p in REF_SETS.glob("*-features") if p.is_dir()):
        name = d.name.removesuffix("-features")
        sources = _read_json(d / "sources.json") or {}
        scores = _read_json(d / "scores.json") or _read_json(d / "models.json") or {}
        models = [k for k in scores if not k.startswith(("_", "[")) and isinstance(scores[k], dict)]
        rows += [_bench_row(name, m, scores[m], sources.get(m, {})) for m in models]
        collections.append({"name": name, "note": sources.get("_note"), "caution": sources.get("_caution"),
                            "models": len(models), "updated": (d / "scores.json").stat().st_mtime if (d / "scores.json").exists() else None})
    fmr = _read_json(FACE_FMR / "results.json")
    matches = sorted(p.name for p in (FACE_FMR / "top_matches").glob("*.jpg")) if fmr else []
    return {"collections": collections, "rows": rows,
            "perturbation": _read_json(REF_SETS / "perturbation_tests.json"),
            "face_fmr": fmr, "face_fmr_matches": matches,
            "face_fmr_updated": (FACE_FMR / "results.json").stat().st_mtime if fmr else None}


@app.get("/api/results/face_fmr/match/{name}")
def face_fmr_match(name: str):
    p = (FACE_FMR / "top_matches" / name).resolve()
    if p.parent != (FACE_FMR / "top_matches").resolve() or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


# ---------- Live recognition from cameras (vision.py) ----------
vision.init(EXTRACTOR, CLIP, GPU_LOCK)
app.include_router(vision.router)

# ---------- AI-image check for uploads and the Mac app's screen overlay (aidetect.py) ----------
aidetect.init(GPU_LOCK)
app.include_router(aidetect.router)

app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    import os
    (store.DATA / "server.pid").write_text(str(os.getpid()))  # lets the Mac app restart a stale server
    print(f"FID Lab running at http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")

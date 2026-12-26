#!/usr/bin/env python3
"""
False-match test: do AI-generated faces trigger face recognition matches against a watchlist of
real people more often than real strangers do?

Recognisers (open models used by self-hosted camera / NVR stacks; weights in data/face_models/):
  arcface-r50   InsightFace buffalo_l w600k_r50 (Frigate "large", CompreFace InsightFace plugin)
  arcface-mbf   InsightFace buffalo_s w600k_mbf (MobileFaceNet, lightweight edge deployments)
  sface         OpenCV zoo SFace 2021dec (OpenCV FaceRecognizerSF)
All three use the same YuNet detector + 5-point alignment, so differences come from the embeddings.

Protocol (1:N, watchlist style)
  gallery   1,000 real FFHQ faces (≈ one photo per person), enrolled clean, as a camera system would
  baseline  2,000 *other* real FFHQ faces = real strangers walking past the camera (minus the
            few whose ArcFace match to the watchlist is >= 0.5: FFHQ repeats some people)
  probes    2,000 faces per set in data/reference_sets/*/face_probes/<set>/ (AI sets + their
            same-pipeline real baselines), each also degraded like camera footage
  threshold set per model on the real-stranger pairs at FMR 1e-3 and 1e-4 (standard operating
            points), plus OpenCV's documented SFace cosine threshold 0.363
  reported  pair FMR (fraction of probe x gallery pairs above threshold) and alarm rate (fraction of
            probes matching anyone on the watchlist), each relative to real strangers

  .venv/bin/python -I tools/face_fmr.py            # results -> data/face_fmr/results.json
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "data" / "face_models"
OUT = PROJECT / "data" / "face_fmr"
REF_SETS = PROJECT / "data" / "reference_sets"
FFHQ_DIR = OUT / "ffhq_real"
N_GALLERY, N_STRANGERS = 1_000, 2_000
FMR_POINTS = (1e-3, 1e-4)
SFACE_COSINE_THR = 0.363  # OpenCV FaceRecognizerSF documentation
SAME_PERSON_SIM = 0.5  # FFHQ repeats people; strangers this close (ArcFace R50) to a watchlist face are dropped
ARCFACE_REF = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- #
# Camera-footage degradations (applied to probes only; the gallery is enrolled clean)
# --------------------------------------------------------------------------- #
def _jpeg(img, q):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _noise(img, sigma, seed):
    a = np.asarray(img, dtype=np.float32) / 255
    a = a + np.random.default_rng(seed).normal(0, sigma, a.shape)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


DEGRADE = {
    "clean": lambda im, s: im,
    "cctv-lowres": lambda im, s: _jpeg(im.resize((80, 80), Image.BICUBIC).resize(im.size, Image.BICUBIC), 35),
    "cctv-blur": lambda im, s: _jpeg(im.filter(ImageFilter.GaussianBlur(1.5)), 50),
    "night-ir": lambda im, s: _jpeg(_noise(im.convert("L").convert("RGB"), 0.06, s), 40),
}


# --------------------------------------------------------------------------- #
# Detection, alignment, embeddings
# --------------------------------------------------------------------------- #
class Pipeline:
    def __init__(self):
        import onnxruntime as ort
        self.det = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (256, 256), 0.6, 0.3)
        self.sface = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        prov, opts = ["CPUExecutionProvider"], ort.SessionOptions()
        opts.log_severity_level = 3  # the exports declare batch 1 but run batched fine; hide the shape warning
        self.arc = {name: ort.InferenceSession(str(MODELS / path), opts, providers=prov)
                    for name, path in (("arcface-r50", "buffalo_l/w600k_r50.onnx"), ("arcface-mbf", "buffalo_s/w600k_mbf.onnx"))}

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(bgr)
        if faces is None or not len(faces):
            return None
        return faces[np.argmax(faces[:, 2] * faces[:, 3])]  # largest face

    def embed(self, images: list[Image.Image]) -> tuple[dict, np.ndarray]:
        """-> ({model: (N, D) unit embeddings, NaN rows where no face}, detected mask)."""
        n = len(images)
        found = np.zeros(n, bool)
        crops, sf = [], []
        for i, im in enumerate(images):
            bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
            f = self.detect(bgr)
            if f is None:
                crops.append(None); sf.append(None)
                continue
            found[i] = True
            M, _ = cv2.estimateAffinePartial2D(f[4:14].reshape(5, 2).astype(np.float32), ARCFACE_REF, method=cv2.LMEDS)
            crops.append(cv2.warpAffine(bgr, M, (112, 112), borderValue=0))
            sf.append(self.sface.feature(self.sface.alignCrop(bgr, f)).ravel())
        out = {}
        idx = np.flatnonzero(found)
        for name, sess in self.arc.items():
            E = np.full((n, 512), np.nan, np.float32)
            inp = sess.get_inputs()[0].name
            for j in range(0, len(idx), 64):
                b = idx[j:j + 64]
                x = np.stack([cv2.cvtColor(crops[k], cv2.COLOR_BGR2RGB) for k in b]).astype(np.float32)
                x = ((x - 127.5) / 127.5).transpose(0, 3, 1, 2)
                E[b] = np.concatenate([sess.run(None, {inp: x[t:t + 1]})[0] for t in range(len(x))]) \
                    if sess.get_inputs()[0].shape[0] == 1 else sess.run(None, {inp: x})[0]
            out[name] = E
        S = np.full((n, 128), np.nan, np.float32)
        S[idx] = np.stack([sf[k] for k in idx]) if len(idx) else S[idx]
        out["sface"] = S
        for k, E in out.items():
            out[k] = E / np.linalg.norm(E, axis=1, keepdims=True)
        return out, found


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def ensure_ffhq():
    """First N_GALLERY + N_STRANGERS real FFHQ faces (256 px, bitmind/ffhq-256 shard 0)."""
    need = N_GALLERY + N_STRANGERS
    if FFHQ_DIR.exists() and len(list(FFHQ_DIR.glob("*.png"))) >= need:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    FFHQ_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROJECT / "data" / ".ingest_downloads" / "ffhq_face"
    f = sorted(x for x in HfApi().list_repo_files("bitmind/ffhq-256", repo_type="dataset") if x.endswith(".parquet"))[0]
    log("downloading FFHQ gallery shard", f)
    p = hf_hub_download("bitmind/ffhq-256", f, repo_type="dataset", local_dir=tmp)
    k = 0
    for rb in pq.ParquetFile(p).iter_batches(columns=["image"], batch_size=256):
        for cell in rb.column(0).to_pylist():
            Image.open(io.BytesIO(cell["bytes"])).convert("RGB").resize((256, 256), Image.BICUBIC).save(FFHQ_DIR / f"{k:05d}.png")
            k += 1
            if k >= need:
                break
        if k >= need:
            break
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def probe_sets() -> dict[str, list[Path]]:
    sets = {}
    for d in sorted(REF_SETS.glob("*/face_probes/*")):
        files = sorted(d.glob("*.png"))
        if len(files) >= 2_000:  # skip sets the ingest is still writing
            sets[f"{d.parent.parent.name.replace('-features', '')}/{d.name}"] = files
    return sets


def cached_embed(pipe, key: str, files: list[Path], degrade: str):
    path = OUT / "emb" / f"{key.replace('/', '__')}__{degrade}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files if k != "found"}, z["found"]
    imgs = [DEGRADE[degrade](Image.open(f).convert("RGB"), i) for i, f in enumerate(files)]
    E, found = pipe.embed(imgs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, found=found, **E)
    return E, found


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def sims(P, G):
    P, G = P[~np.isnan(P[:, 0])], G[~np.isnan(G[:, 0])]
    return P @ G.T


def rates(S, thr):
    return {"pair_fmr": float((S >= thr).mean()), "alarm_rate": float((S.max(1) >= thr).mean())}


def montage(S, probe_files, gal_files, found_p, found_g, dest, k=8):
    """Top-k most similar (probe, gallery) pairs side by side, for checking matches by eye."""
    pi, gi = np.flatnonzero(found_p), np.flatnonzero(found_g)
    best = S.max(1)
    order = np.argsort(-best)[:k]
    tiles = []
    for r in order:
        a = Image.open(probe_files[pi[r]]).convert("RGB").resize((128, 128))
        b = Image.open(gal_files[gi[S[r].argmax()]]).convert("RGB").resize((128, 128))
        t = Image.new("RGB", (256, 128)); t.paste(a, (0, 0)); t.paste(b, (128, 0))
        tiles.append(t)
    m = Image.new("RGB", (256 * 4, 128 * ((len(tiles) + 3) // 4)), "white")
    for i, t in enumerate(tiles):
        m.paste(t, ((i % 4) * 256, (i // 4) * 128))
    m.save(dest, quality=90)
    return [round(float(best[r]), 4) for r in order]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_ffhq()
    ffhq = sorted(FFHQ_DIR.glob("*.png"))
    gal_files, str_files = ffhq[:N_GALLERY], ffhq[N_GALLERY:N_GALLERY + N_STRANGERS]
    sets = probe_sets()
    log(f"gallery {len(gal_files)}, strangers {len(str_files)}, probe sets: {list(sets)}")
    pipe = Pipeline()

    G, found_g = cached_embed(pipe, "ffhq/gallery", gal_files, "clean")
    results = {"protocol": __doc__.split("Protocol")[1].split("  .venv")[0].strip(),
               "gallery_detected": int(found_g.sum()), "thresholds": {}, "sets": {}}
    # FFHQ has no identity labels and contains the same people several times, so drop strangers whose
    # clean ArcFace R50 match to anyone on the watchlist is in the same-person range
    E0, f0 = cached_embed(pipe, "ffhq/strangers", str_files, "clean")
    keep = np.zeros(len(str_files), bool)
    keep[np.flatnonzero(f0)] = sims(E0["arcface-r50"], G["arcface-r50"]).max(1) < SAME_PERSON_SIM
    results["strangers_dropped_as_same_person"] = int(f0.sum() - keep.sum())
    log(f"dropped {results['strangers_dropped_as_same_person']} strangers as likely watchlist repeats")
    base = {}
    for deg in DEGRADE:
        E, found = cached_embed(pipe, "ffhq/strangers", str_files, deg)
        E = {m: np.where(keep[:, None], v, np.nan) for m, v in E.items()}
        base[deg] = ({m: sims(E[m], G[m]) for m in G}, found & keep)

    for m in G:  # operating points from clean real strangers
        S = np.sort(base["clean"][0][m].ravel())[::-1]
        th = {f"fmr_{p:g}": float(S[int(p * len(S))]) for p in FMR_POINTS}
        if m == "sface":
            th["opencv_default"] = SFACE_COSINE_THR
        results["thresholds"][m] = th
    log("thresholds", json.dumps(results["thresholds"]))

    montages = OUT / "top_matches"
    montages.mkdir(exist_ok=True)
    for key, files in {"ffhq/strangers (real baseline)": str_files, **sets}.items():
        results["sets"][key] = {}
        for deg in DEGRADE:
            if key.startswith("ffhq/strangers"):
                Sm, found = base[deg]
            else:
                E, found = cached_embed(pipe, key, files, deg)
                Sm = {m: sims(E[m], G[m]) for m in G}
            row = {"n": len(files), "detected": float(found.mean())}
            for m, S in Sm.items():
                r = {}
                for tn, thr in results["thresholds"][m].items():
                    r[tn] = rates(S, thr)
                    b = rates(base[deg][0][m], thr)
                    r[tn]["alarm_vs_real_strangers"] = r[tn]["alarm_rate"] / b["alarm_rate"] if b["alarm_rate"] else None
                r["mean_top1_sim"] = float(S.max(1).mean())
                if deg == "clean":
                    r["top_pairs_sim"] = montage(S, files, gal_files, found, found_g,
                                                 montages / f"{key.split(' ')[0].replace('/', '__')}__{m}.jpg")
                row[m] = r
            results["sets"][key][deg] = row
            a = row["arcface-r50"]["fmr_0.001"]
            log(f"{key:55} {deg:12} det {row['detected']:.3f}  arcface-r50 alarm@1e-3 {a['alarm_rate']:.4f}")
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
    log("wrote", OUT / "results.json")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Face-image benchmarks (FFHQ, CelebA-HQ) that every image set and every single
image in FID Lab is scored against with FID, KID and CMMD.

  python benchmarks.py setup     # download / build both benchmarks (one-time, ~10 GB download)
  python benchmarks.py status

FFHQ       70,000 faces. FID uses the official clean-fid statistics ("legacy_pytorch", 256 px:
           the same Inception weights and preprocessing as this app). KID, nearest-neighbour
           lookup and CMMD need per-image data, which clean-fid does not publish, so the 256 px
           images are downloaded and featurised locally. The build is only accepted if those
           features reproduce the official clean-fid statistics (FID between them < 1).
CelebA-HQ  30,000 faces. No official statistics exist, so features are computed locally
           with the same Inception network from the 256 px images; keeping the per-image
           features also enables KID and nearest-neighbour lookup (memorisation check).

CMMD references are CLIP ViT-L/14@336 embeddings of a fixed random sample of CLIP_REF_N
images per benchmark (seed 0), embedded exactly like google-research/cmmd does.

Per image we report the Mahalanobis distance to the benchmark's Gaussian (the same Gaussian
FID uses), divided by its expected value for a benchmark image (= feature dimension):
1.0 is as typical as an average benchmark image, larger means less like the benchmark.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

import fid_tester as ft
import store

BENCH_DIR = store.DATA / "benchmarks"
RES = 256  # both benchmarks are scored at 256x256
CLIP_REF_N = 10_000  # CMMD reference sample per benchmark
FFHQ_VERIFY_MAX_FID = 1.0  # rebuilt FFHQ features must match the official clean-fid stats this closely

BENCHMARKS = {
    "ffhq": {
        "name": "FFHQ",
        "images": 70000,
        "file": "ffhq_legacy_pytorch_trainval70k_256.npz",
        "url": "https://www.cs.cmu.edu/~clean-fid/stats/ffhq_legacy_pytorch_trainval70k_256.npz",
        "features_file": "ffhq_features_256.npz",
        "hf_dataset": "bitmind/ffhq-256",
        "source": "clean-fid precomputed statistics (legacy_pytorch, trainval70k, 256 px); per-image features "
                  "from bitmind/ffhq-256 on Hugging Face, verified against those statistics",
    },
    "celebahq": {
        "name": "CelebA-HQ",
        "images": 30000,
        "file": "celebahq_256.npz",
        "hf_dataset": "korexyz/celeba-hq-256x256",
        "source": "korexyz/celeba-hq-256x256 on Hugging Face, Inception features computed locally (256 px)",
    },
}
CELEBA_THUMBS = BENCH_DIR / "celebahq_images"
BUILD_MARKER = BENCH_DIR / "benchmarks.building"  # {"pid", "name", "done", "total"} while a build runs


def build_in_progress() -> dict | None:
    """Progress of a benchmark build running in *any* process (app or command line)."""
    import os
    try:
        info = json.loads(BUILD_MARKER.read_text())
        os.kill(info["pid"], 0)  # raises if that process is gone
        return info
    except (OSError, ValueError, KeyError):
        return None


def path_for(key: str) -> Path:
    return BENCH_DIR / BENCHMARKS[key]["file"]


def features_path(key: str) -> Path:
    """Where the per-image Inception features live (CelebA-HQ keeps them in its stats file)."""
    return BENCH_DIR / BENCHMARKS[key].get("features_file", BENCHMARKS[key]["file"])


def clip_path(key: str) -> Path:
    return BENCH_DIR / f"{key}_clip.npz"


def thumbs_dir(key: str) -> Path:
    return BENCH_DIR / f"{key}_images"


def raw_dir(key: str) -> Path:
    return BENCH_DIR / f"{key}_raw"


def is_ready(key: str) -> bool:
    """FID can be scored (the statistics exist)."""
    return path_for(key).is_file()


def has_features(key: str) -> bool:
    if not features_path(key).is_file():
        return False
    with np.load(features_path(key)) as d:
        return "features" in d.files


def has_clip(key: str) -> bool:
    return clip_path(key).is_file()


def is_complete(key: str) -> bool:
    return is_ready(key) and has_features(key) and has_clip(key)


def _meta() -> dict:
    try:
        return json.loads((BENCH_DIR / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


def _save_meta(key: str, **kv):
    m = _meta()
    m.setdefault(key, {}).update(kv)
    (BENCH_DIR / "meta.json").write_text(json.dumps(m, indent=1))


def status() -> list[dict]:
    meta = _meta()
    return [{"key": k, "name": b["name"], "images": b["images"], "source": b["source"],
             "ready": is_ready(k), "kid": has_features(k), "cmmd": has_clip(k), "complete": is_complete(k),
             **({"verify_fid": meta[k]["verify_fid"]} if "verify_fid" in meta.get(k, {}) else {}),
             **({"cmmd_n": meta[k]["clip_n"]} if "clip_n" in meta.get(k, {}) else {})}
            for k, b in BENCHMARKS.items()]


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def setup_ffhq(log=print):
    """Official clean-fid FFHQ statistics (all FID scoring against FFHQ uses these)."""
    dest = path_for("ffhq")
    if dest.is_file():
        return
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    log("Downloading FFHQ statistics")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(BENCHMARKS["ffhq"]["url"], tmp)
    with np.load(tmp) as d:
        assert d["mu"].shape == (2048,) and d["sigma"].shape == (2048, 2048), "unexpected FFHQ stats file"
    tmp.rename(dest)


def _shards(key: str, log) -> list[Path]:
    """Download the dataset's parquet shards (Hugging Face parquet API; train split first)."""
    raw = raw_dir(key)
    raw.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/datasets/{BENCHMARKS[key]['hf_dataset']}/parquet"
    with urllib.request.urlopen(api) as r:
        splits = json.load(r)["default"]
    shards = []
    for split, urls in splits.items():
        for i, url in enumerate(urls):
            dest = raw / f"{split}_{i}.parquet"
            if not dest.is_file():
                log(f"Downloading {BENCHMARKS[key]['name']} shard {dest.name} ({len(shards) + 1}/"
                    f"{sum(map(len, splits.values()))})")
                urllib.request.urlretrieve(url, dest.with_suffix(".part"))
                dest.with_suffix(".part").rename(dest)
            shards.append(dest)
    return shards


def _iter_images(shards: list[Path]):
    """Yields (row index, 256x256 RGB PIL image). Rows are numbered by the file name when the
    dataset stores one (FFHQ's 00000.png ...), else by position (CelebA-HQ)."""
    import pyarrow.parquet as pq
    from PIL import Image
    pos = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        col = next(n for n in pf.schema_arrow.names if n.lower() in ("image", "img"))
        for rb in pf.iter_batches(columns=[col], batch_size=256):
            for cell in rb.column(0).to_pylist():
                m = re.fullmatch(r"(\d+)\.\w+", Path(cell.get("path") or "").name) if isinstance(cell, dict) else None
                img = ft.open_image(cell["bytes"] if isinstance(cell, dict) else cell)
                if img.size != (RES, RES):
                    img = img.resize((RES, RES), Image.BICUBIC)
                yield (int(m.group(1)) if m else pos), img
                pos += 1


def clip_rows(key: str) -> np.ndarray:
    """The fixed benchmark rows used as the CMMD reference."""
    n = BENCHMARKS[key]["images"]
    return np.sort(np.random.default_rng(0).choice(n, min(CLIP_REF_N, n), replace=False))


def setup_extras(key: str, extractor, clip=None, log=print, progress=None, keep_raw=False):
    """Per-image Inception features (KID, nearest neighbours, thumbnails) and CLIP embeddings (CMMD)."""
    need_feats, need_clip = not has_features(key), clip is not None and not has_clip(key)
    if not (need_feats or need_clip):
        return
    import os
    other = build_in_progress()
    if other and other["pid"] != os.getpid():
        raise RuntimeError(f"{other.get('name', 'A benchmark')} is already being built by process {other['pid']} "
                           f"({other.get('done', 0):,}/{other.get('total', 0):,} images)")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    name = BENCHMARKS[key]["name"]
    BUILD_MARKER.write_text(json.dumps({"pid": os.getpid(), "name": name, "done": 0, "total": 0}))
    try:
        _build(key, extractor, clip if need_clip else None, need_feats, log, progress)
    finally:
        BUILD_MARKER.unlink(missing_ok=True)
    if not keep_raw:
        shutil.rmtree(raw_dir(key), ignore_errors=True)


def _build(key, extractor, clip, need_feats, log, progress):
    import os
    import torch
    from PIL import Image

    spec = BENCHMARKS[key]
    name, total = spec["name"], spec["images"]
    shards = _shards(key, log)
    thumbs = thumbs_dir(key)
    if need_feats:
        thumbs.mkdir(parents=True, exist_ok=True)
    want_clip = set(clip_rows(key).tolist()) if clip is not None else set()
    F = np.zeros((total, 2048), dtype=np.float32) if need_feats else None
    seen = np.zeros(total, dtype=bool)
    C, crow = [], []
    ibatch, iidx, cbatch, cidx = [], [], [], []

    def flush_inception():
        x = torch.from_numpy(np.stack(ibatch)).permute(0, 3, 1, 2)
        F[iidx] = extractor(x)
        ibatch.clear(); iidx.clear()

    def flush_clip():
        C.append(clip(torch.from_numpy(np.stack(cbatch)).permute(0, 3, 1, 2)))
        crow.extend(cidx)
        cbatch.clear(); cidx.clear()

    what = " and ".join(w for w, on in (("Inception features", need_feats), ("CLIP embeddings", clip is not None)) if on)
    log(f"Extracting {name} {what} from {total:,} images")
    done = 0
    for row, img in _iter_images(shards):
        if row >= total or seen[row]:
            raise RuntimeError(f"{name}: unexpected or duplicate row {row}")
        seen[row] = True
        if need_feats:
            img.resize((128, 128), Image.BICUBIC).save(thumbs / f"{row:05d}.jpg", quality=88)
            ibatch.append(np.asarray(img, dtype=np.float32) / 255.0)
            iidx.append(row)
            if len(ibatch) == 50:
                flush_inception()
        if row in want_clip:
            cbatch.append(ft.clip_preprocess(img))
            cidx.append(row)
            if len(cbatch) == 32:
                flush_clip()
        done += 1
        if progress and done % 50 == 0:
            progress(done, total)
        if done % 500 == 0:
            BUILD_MARKER.write_text(json.dumps({"pid": os.getpid(), "name": name, "done": done, "total": total}))
    if ibatch:
        flush_inception()
    if cbatch:
        flush_clip()
    if not seen.all():
        raise RuntimeError(f"{name}: only {seen.sum():,} of {total:,} images found in the download")

    if need_feats:
        mu, sigma = ft.feature_stats(F)
        if key == "ffhq":
            with np.load(path_for("ffhq")) as d:
                verify = ft.frechet_distance(d["mu"], d["sigma"], mu, sigma)
            log(f"FFHQ rebuilt features vs official clean-fid statistics: FID {verify:.4f}")
            if verify > FFHQ_VERIFY_MAX_FID:
                raise RuntimeError(f"Downloaded FFHQ images don't match the official statistics (FID {verify:.2f}); "
                                   "refusing to use them")
            np.savez(features_path(key), features=F.astype(np.float16))
            _save_meta(key, verify_fid=verify)
        else:
            np.savez(path_for(key), mu=mu, sigma=sigma, features=F.astype(np.float16))
        log(f"Saved {name} features for {total:,} images")
    if clip is not None:
        E = np.concatenate(C)
        order = np.argsort(crow)
        E, rows = E[order], np.asarray(crow)[order]
        np.savez(clip_path(key), emb=E.astype(np.float32), rows=rows, kernel_mean=ft.rbf_kernel_mean(E, E))
        _save_meta(key, clip_n=len(E))
        log(f"Saved {name} CMMD reference ({len(E):,} CLIP embeddings)")


def setup_celebahq(extractor, log=print, progress=None, keep_raw=False, clip=None):
    """Download CelebA-HQ (~3 GB), extract Inception features + 128 px thumbnails, save stats."""
    setup_extras("celebahq", extractor, clip, log, progress, keep_raw)


def setup_all(extractor, clip=None, log=print, progress=None):
    setup_ffhq(log)
    for key in BENCHMARKS:
        setup_extras(key, extractor, clip, log, progress)
    load.cache_clear()


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
class Reference:
    def __init__(self, key: str):
        with np.load(path_for(key)) as d:
            self.mu = d["mu"].astype(np.float64)
            self.sigma = d["sigma"].astype(np.float64)
            feats = d["features"] if "features" in d.files else None
        if feats is None and has_features(key):
            with np.load(features_path(key)) as d:
                feats = d["features"]
        self.key, self.dim = key, len(self.mu)
        w, V = np.linalg.eigh(self.sigma)
        w = np.maximum(w, w.max() * 1e-6)  # guard near-singular directions
        self.whiten = V / np.sqrt(w)
        self.feats = None if feats is None else np.asarray(feats, dtype=np.float16)  # float16 keeps 70k x 2048 at 287 MB
        if self.feats is not None:
            self.inv_norm = np.concatenate([1 / (np.linalg.norm(self.feats[i:i + 8192].astype(np.float32), axis=1) + 1e-12)
                                            for i in range(0, len(self.feats), 8192)])
            self.self_ratio = np.sort(self.ratio(self.feats))
        self.clip, self.clip_kernel_mean = None, None
        if has_clip(key):
            with np.load(clip_path(key)) as d:
                self.clip, self.clip_kernel_mean = d["emb"].astype(np.float32), float(d["kernel_mean"])

    def ratio(self, X) -> np.ndarray:
        """Mahalanobis distance^2 / dim. Averages 1.0 over the benchmark's own images."""
        out = []
        for i in range(0, len(X), 4096):
            z = (np.asarray(X[i:i + 4096], dtype=np.float64) - self.mu) @ self.whiten
            out.append((z * z).sum(1) / self.dim)
        return np.concatenate(out)

    def percentile(self, ratios) -> np.ndarray | None:
        if self.feats is None:
            return None
        return np.searchsorted(self.self_ratio, ratios) / len(self.self_ratio) * 100

    def nearest(self, X) -> tuple[np.ndarray, np.ndarray] | None:
        """Most cosine-similar benchmark image for each row of X (chunked over the benchmark)."""
        if self.feats is None:
            return None
        U = np.asarray(X, dtype=np.float32)
        U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
        best = np.full(len(U), -np.inf, dtype=np.float32)
        idx = np.zeros(len(U), dtype=np.int64)
        for j in range(0, len(self.feats), 16384):
            R = self.feats[j:j + 16384].astype(np.float32) * self.inv_norm[j:j + 16384, None]
            for i in range(0, len(U), 2048):
                s = U[i:i + 2048] @ R.T
                k = s.argmax(1)
                v = s[np.arange(len(k)), k]
                better = v > best[i:i + 2048]
                best[i:i + 2048][better] = v[better]
                idx[i:i + 2048][better] = k[better] + j
        return idx, best

    def set_scores(self, X, C=None) -> dict:
        """FID (+ KID with per-image features, + CMMD when the set's CLIP embeddings C are given)."""
        out = {"fid": ft.frechet_distance(self.mu, self.sigma, *ft.feature_stats(X))}
        if self.feats is not None and len(X) >= 4:
            m = max(2, min(1000, len(X) // 2))
            out["kid_mean"], out["kid_std"] = ft.kernel_inception_distance(self.feats, np.asarray(X), subset_size=m)
        if self.clip is not None and C is not None and len(C):
            out["cmmd"] = ft.cmmd(self.clip, C, self.clip_kernel_mean)
        return out

    def image_scores(self, X) -> dict:
        r = self.ratio(X)
        out = {"ratio": r}
        if self.feats is not None:
            out["pct"] = self.percentile(r)
            out["nn"], out["nn_sim"] = self.nearest(X)
        return out


@lru_cache(maxsize=None)
def load(key: str) -> Reference:
    return Reference(key)


def ready_refs() -> list[Reference]:
    return [load(k) for k in BENCHMARKS if is_ready(k)]


def single_image(feat: np.ndarray) -> dict:
    """Scores for one image (used by the Compare page)."""
    out = {}
    for ref in ready_refs():
        s = ref.image_scores(feat[None])
        out[ref.key] = {"name": BENCHMARKS[ref.key]["name"], "ratio": float(s["ratio"][0])}
        if "pct" in s:
            out[ref.key].update(pct=float(s["pct"][0]), nn=int(s["nn"][0]), nn_sim=float(s["nn_sim"][0]))
    return out


def bench_features_for_set(set_row: dict, run: dict, extractor, progress=None) -> np.ndarray:
    """Inception features of the set at 256x256, reusing the run's features when they already are."""
    files = store.get_set_files(set_row["id"])
    if run.get("resize") == RES or (run.get("resize") is None and
                                     all(ft.image_size(Path(f)) == (RES, RES) for f in files)):
        return store.load_feats(set_row["id"])
    return ft.extract_file_features(files, extractor, resize=RES, progress=progress, desc=set_row["label"])


def ensure_run_clip(run_id: int, clip, progress=None) -> bool:
    """CLIP embeddings for every set of a run, and set-level CMMD vs the run's real set, when missing."""
    run = store.get_run(run_id)
    if run is None or clip is None:
        return False
    todo = [s for s in run["sets"] if store.load_clip(s["id"]) is None]
    for k, s in enumerate(todo):
        store.save_clip(s["id"], ft.extract_clip_features(
            store.get_set_files(s["id"]), clip, desc=s["label"],
            progress=(lambda d, t, k=k: progress((k + d / t) / len(todo))) if progress else None))
    real = next(s for s in run["sets"] if s["role"] == "real")
    real_clip = store.load_clip(real["id"])
    for s in run["sets"]:
        if s["role"] == "fake" and s.get("cmmd") is None:
            store.save_set_cmmd(s["id"], ft.cmmd(real_clip, store.load_clip(s["id"])))
    return True


def run_needs_scoring(run: dict, clip_ok: bool) -> bool:
    """True when a ready benchmark could add a score this run doesn't have yet."""
    for ref in ready_refs():
        for s in run["sets"]:
            b = s["bench"].get(ref.key)
            if b is None or (ref.feats is not None and b.get("kid_mean") is None) \
                    or (clip_ok and ref.clip is not None and b.get("cmmd") is None):
                return True
    return clip_ok and any(s["role"] == "fake" and s.get("cmmd") is None for s in run["sets"])


def score_run(run_id: int, extractor, clip=None, progress=None, log=print) -> bool:
    """Score every set (and every image in it) of a run against all ready benchmarks."""
    refs = ready_refs()
    run = store.get_run(run_id)
    if not refs or run is None:
        return False
    if clip is not None:
        ensure_run_clip(run_id, clip)
    for k, s in enumerate(run["sets"]):
        log(f"Scoring {s['label']} against {', '.join(BENCHMARKS[r.key]['name'] for r in refs)}")
        X = bench_features_for_set(
            s, run, extractor,
            progress=(lambda d, t, k=k: progress((k + d / t) / len(run["sets"]))) if progress else None)
        C = store.load_clip(s["id"])
        per_image = {}
        for ref in refs:
            store.save_bench_score(s["id"], ref.key, **ref.set_scores(X, C))
            for name, arr in ref.image_scores(X).items():
                per_image[f"{ref.key}_{name}"] = arr
        store.save_image_scores(s["id"], per_image)
    return True


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    store.init()
    if cmd == "setup":
        device = ft.pick_device(None)
        ex = ft.InceptionFeatures(device)
        cl = ft.ClipFeatures(device) if ft.clip_available() else None
        if cl is None:
            print("transformers is not installed: CMMD references will be skipped (pip install transformers)")
        setup_all(ex, cl, progress=lambda d, t: print(f"\r  {d:,}/{t:,}", end="", flush=True))
        print()
        for run in store.list_runs():
            score_run(run["id"], ex, cl)
    for b in status():
        parts = [w for w, on in (("FID", b["ready"]), ("KID", b["kid"]), ("CMMD", b["cmmd"])) if on]
        print(f"{b['name']:<10} {(' + '.join(parts) or 'not set up'):<18} {b['source']}")

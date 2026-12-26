"""Ingest new face reference sets into FID Lab's data/reference_sets/ (same format as the bitmind set).

Per set: X = Inception pool3 @256px (first N=10k images), C = CLIP ViT-L/14@336 (first 5k),
original_index (dataset row). scores.json per collection: FID/KID/CMMD vs FFHQ + CelebA-HQ benchmarks
(+ vs the collection's same-pipeline real baseline when it has one).

usage: .venv/bin/python -I tools/ingest_reference_sets.py data/.ingest_downloads [collection ...]
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

# hf-xet transfers can hang silently at 0 bytes; plain HTTPS with a timeout is reliable
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import numpy as np  # noqa: E402

import benchmarks as bm  # noqa: E402
import fid_tester as ft  # noqa: E402

N, NC, RES = 10_000, 5_000, 256
N_PROBE = 2_000  # 256 px PNGs kept per set for face-recognition tests (tools/face_fmr.py)
OUT = PROJECT / "data" / "reference_sets"

COLLECTIONS = {
    "bitmind-celebahq256-features": {
        "baseline": "bitmind-celebahq-real-faces",
        "sets": {
            "bitmind-celebahq-real-faces": {"hf": "bitmind/celeb-a-hq_training_untransformed_faces", "family": "real",
                                            "note": "real CelebA-HQ photos re-cropped by BitMind's face pipeline: the same-pipeline baseline for the *-faces sets"},
            "sdxl-faces": {"hf": "bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0___256_training_untransformed_faces",
                           "family": "text-to-image diffusion"},
            "flux-faces": {"hf": "bitmind/celeb-a-hq___FLUX.1-dev_training_faces", "family": "text-to-image flow",
                           "note": "BitMind publishes no 'untransformed' FLUX crops; may include augmentation"},
        },
    },
    "bitmind-diffface-features": {
        "baseline": "diffface-real",
        "sets": {
            "diffface-real": {"hf": "bitmind/DiffFace-Real", "family": "real"},
            "diffface-ldm": {"hf": "bitmind/DiffFace-LDM", "family": "latent diffusion"},
        },
    },
    "stylegan1-140k-features": {
        "sets": {
            "stylegan1": {"hf": "TheKernel01/140k-Real-and-Fake-Faces", "family": "GAN",
                          "filter": ("generator", 1),
                          "note": "fake half of the Kaggle 140k set = Bojan's '1M Fake Faces' (StyleGAN v1, 1024px, JPEG)"},
        },
    },
    "tpdne-stylegan2-features": {
        "sets": {
            "tpdne": {"hf": "javi22/this-person-does-not-exist-10k", "family": "GAN", "files": "jpg",
                      "note": "thispersondoesnotexist.com scrapes (StyleGAN2 1024px, served as JPEG)"},
        },
    },
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def iter_parquet(spec, dl: Path):
    """Download parquet shards in order until N images (after filtering) are yielded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(spec["hf"], repo_type="dataset") if f.endswith(".parquet"))
    files = [f for f in files if "/train" in f or "train-" in f] or files
    shards_used, n, pos = [], 0, 0
    for f in files:
        p = Path(hf_hub_download(spec["hf"], f, repo_type="dataset", local_dir=dl))
        shards_used.append(f)
        pf = pq.ParquetFile(p)
        cols = [c for c in pf.schema_arrow.names if c in ("image", "original_index") or (spec.get("filter") and c == spec["filter"][0])]
        for rb in pf.iter_batches(columns=cols, batch_size=256):
            d = rb.to_pydict()
            for i, cell in enumerate(d["image"]):
                row = d["original_index"][i] if "original_index" in d else pos
                pos += 1
                if spec.get("filter") and d[spec["filter"][0]][i] != spec["filter"][1]:
                    continue
                yield row, (cell["bytes"] if isinstance(cell, dict) else cell)
                n += 1
                if n >= N:
                    spec["_shards"] = shards_used
                    return
    spec["_shards"] = shards_used


def iter_files(spec, dl: Path):
    from huggingface_hub import snapshot_download
    snapshot_download(spec["hf"], repo_type="dataset", local_dir=dl, allow_patterns=[f"*.{spec['files']}"], max_workers=2)  # 1 request per file: stay under the anonymous rate limit
    import re
    paths = sorted(dl.glob(f"*.{spec['files']}"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    for p in paths[:N]:
        yield int(re.sub(r"\D", "", p.stem) or 0), p.read_bytes()


def extract(spec, dl, inc, clip, probe_dir=None):
    import torch
    from PIL import Image
    it = iter_files(spec, dl) if spec.get("files") else iter_parquet(spec, dl)
    X, C, rows, ib, cb = [], [], [], [], []
    if probe_dir:
        probe_dir.mkdir(parents=True, exist_ok=True)
    for row, data in it:
        img = ft.open_image(data)
        if img.size != (RES, RES):
            img = img.resize((RES, RES), Image.BICUBIC)
        if probe_dir and len(rows) < N_PROBE:
            img.save(probe_dir / f"{len(rows):05d}.png")
        rows.append(row)
        ib.append(np.asarray(img, dtype=np.float32) / 255.0)
        if len(ib) == 50:
            X.append(inc(torch.from_numpy(np.stack(ib)).permute(0, 3, 1, 2))); ib.clear()
        if len(rows) <= NC:
            cb.append(ft.clip_preprocess(img))
            if len(cb) == 32:
                C.append(clip(torch.from_numpy(np.stack(cb)).permute(0, 3, 1, 2))); cb.clear()
        if len(rows) % 1000 == 0:
            log(f"   {len(rows):,} images")
    if ib:
        X.append(inc(torch.from_numpy(np.stack(ib)).permute(0, 3, 1, 2)))
    if cb:
        C.append(clip(torch.from_numpy(np.stack(cb)).permute(0, 3, 1, 2)))
    return np.concatenate(X).astype(np.float32), np.concatenate(C).astype(np.float32), np.asarray(rows, dtype=np.int64)


def score(X, C, refs, baseline=None):
    out = {}
    for ref in refs:
        s = ref.set_scores(X, C)
        out[ref.key] = {"fid_10k": s["fid"], "kid_x1e3": s.get("kid_mean", np.nan) * 1e3,
                        "kid_std_x1e3": s.get("kid_std", np.nan) * 1e3, "cmmd": s.get("cmmd"),
                        "mean_ratio": float(ref.ratio(X).mean())}
    if baseline is not None:
        bX, bC = baseline
        out["baseline_real"] = {"fid_10k": ft.frechet_distance(*ft.feature_stats(bX), *ft.feature_stats(X)),
                                "cmmd": ft.cmmd(bC, C)}
    return out


def main():
    dl_root = Path(sys.argv[1])
    wanted = sys.argv[2:] or list(COLLECTIONS)
    dev = ft.pick_device(None)
    inc, clip = ft.InceptionFeatures(dev), ft.ClipFeatures(dev)
    refs = bm.ready_refs()
    log("device", dev, "| refs", [r.key for r in refs])
    for cname in wanted:
        coll = COLLECTIONS[cname]
        odir = OUT / cname
        odir.mkdir(parents=True, exist_ok=True)
        scores_p = odir / "scores.json"
        scores = json.loads(scores_p.read_text()) if scores_p.exists() else {}
        sources = {"_note": f"First {N:,} images (shard/file order) of each Hugging Face dataset; X = Inception pool3 @256px, "
                            f"C = CLIP ViT-L/14@336 (first {NC:,}), original_index = source row; face_probes/<set>/ = first {N_PROBE:,} images at 256 px. Extracted "
                            f"{time.strftime('%Y-%m-%d')} with FID Lab's own extractors."}
        base = None
        for name, spec in coll["sets"].items():
            out = odir / f"{name}_{N}.npz"
            probes = odir / "face_probes" / name
            if out.exists() and (len(list(probes.glob("*.png"))) >= N_PROBE if probes.exists() else False):
                log(f"{cname}/{name}: cached")
                with np.load(out) as z:
                    X, C = z["X"], z["C"]
            else:
                log(f"{cname}/{name}: {spec['hf']}")
                dl = dl_root / name
                X, C, rows = extract(spec, dl, inc, clip, probes)
                if len(X) < N:
                    log(f"   WARNING only {len(X):,} images")
                np.savez(out, X=X, C=C, original_index=rows)
                shutil.rmtree(dl, ignore_errors=True)
            if name == coll.get("baseline"):
                base = (X.astype(np.float64), C)
            scores[name] = score(X, C, refs, base if name != coll.get("baseline") else None)
            scores[name]["n"] = int(len(X))
            sources[name] = {k: v for k, v in spec.items() if k in ("hf", "family", "note", "_shards")}
            log(f"   {name}: " + ", ".join(f"{k} FID {v['fid_10k']:.2f}" for k, v in scores[name].items() if isinstance(v, dict)))
            scores_p.write_text(json.dumps(scores, indent=1, default=float))
        prev = json.loads((odir / "sources.json").read_text()) if (odir / "sources.json").exists() else {}
        (odir / "sources.json").write_text(json.dumps({**prev, **sources}, indent=1))
    log("done")


if __name__ == "__main__":
    main()

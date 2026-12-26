"""Build the AI-image detector's training data: a manifest of real / generated images and their CLIP embeddings.

Sources (licences recorded in data/aidetect_data/sources.json; see the note there before any commercial use):
  defactify   Defactify / MS COCO AI (Roy et al. 2026): real COCO photos + Stable Diffusion 2.1, SDXL, SD3,
              DALL-E 3 and Midjourney v6 images for the same captions. Its own train / validation / test split.
  openimages  Real Open Images V7 photos already on this drive for the Recognize tab (data/vision_data/images/oi_*).
  faces       FID Lab's face reference probes (data/reference_sets/*/face_probes): real CelebA-HQ / DiffFace
              crops vs FLUX, SDXL, LDM, StyleGAN 1 and StyleGAN 2 faces, all 256 px through the same pipeline.

Embeddings: CLIP ViT-L/14 at 224 px (aidetect.Backbone). Training images get 2 random social-app degradations each
(aidetect.degrade); validation images the "reel" level; test images every fixed level in aidetect.LEVELS.
Resumable: work is saved in chunks under data/aidetect_data/features/.

usage: .venv/bin/python -I tools/aidetect_data.py [--manifest-only] [--test-cap 10000]
"""
import argparse
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import numpy as np  # noqa: E402

import aidetect as ad  # noqa: E402
import fid_tester as ft  # noqa: E402

DATA = PROJECT / "data" / "aidetect_data"
FEATS = DATA / "features"
MANIFEST = DATA / "manifest.json"
DEF_GEN = {0: "real", 1: "sd2.1", 2: "sdxl", 3: "sd3", 4: "dalle3", 5: "midjourney6"}
FACE_SETS = {  # face_probes dir -> generator name
    "bitmind-celebahq256-features/bitmind-celebahq-real-faces": "real",
    "bitmind-diffface-features/diffface-real": "real",
    "bitmind-celebahq256-features/flux-faces": "flux-face",
    "bitmind-celebahq256-features/sdxl-faces": "sdxl-face",
    "bitmind-diffface-features/diffface-ldm": "ldm-face",
    "stylegan1-140k-features/stylegan1": "stylegan1-face",
    "tpdne-stylegan2-features/tpdne": "stylegan2-face",
}
TRAIN_VIEWS = 2
CROP_TRAIN, CROP_TEST = 15000, 3000


def crop_subset(entries: list, n: int) -> list:
    keep = set(sorted((e["file"] for e in entries), key=lambda f: hashlib.md5(("c" + f).encode()).hexdigest())[:n])
    return [e for e in entries if e["file"] in keep]  # file order kept
CHUNK = 2048


def _split(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def defactify_entries() -> list:
    """One entry per Defactify row; images are read straight from the parquet files (the exFAT drive creates
    only ~30 files a second, so unpacking 96k JPEGs would take an hour)."""
    import pyarrow.parquet as pq
    out = []
    for f in sorted((DATA / "defactify" / "data").glob("*.parquet")):
        if f.name.startswith("._"):
            continue
        split = {"validation": "val"}.get(f.name.split("-")[0], f.name.split("-")[0])
        t = pq.read_table(f, columns=["Label_A", "Label_B"])
        for row, (a, b) in enumerate(zip(t["Label_A"].to_pylist(), t["Label_B"].to_pylist())):
            out.append({"file": f"defactify/data/{f.name}#{row}", "label": int(a), "gen": DEF_GEN[int(b)],
                        "source": "defactify", "split": split})
    return out


class _Parquet:
    """Per-worker cache of one parquet row group's images (items arrive in file order)."""

    def __init__(self):
        self.key, self.rows, self.bounds = None, None, {}

    def get(self, rel: str, row: int) -> bytes:
        import pyarrow.parquet as pq
        path = DATA / rel
        if rel not in self.bounds:
            md = pq.ParquetFile(path).metadata
            starts = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
            self.bounds[rel] = starts
        starts = self.bounds[rel]
        g = int(np.searchsorted(starts, row, side="right") - 1)
        if self.key != (rel, g):
            self.rows = pq.ParquetFile(path).read_row_group(g, columns=["Image"])["Image"].to_pylist()
            self.key = (rel, g)
        return self.rows[row - starts[g]]["bytes"]


_PQ = threading.local()  # one row-group cache per decoding thread


def local_sets() -> list:
    out = []
    oi = sorted(p for p in (PROJECT / "data" / "vision_data" / "images").glob("oi_*.jpg"))
    for p in oi:
        out.append({"file": str(p.relative_to(PROJECT / "data")), "root": "data", "label": 0, "gen": "real",
                    "source": "openimages", "split": _split(p.name)})
    for d, gen in FACE_SETS.items():
        a, b = d.split("/")
        for p in sorted((PROJECT / "data" / "reference_sets" / a / "face_probes" / b).glob("*.png")):
            if p.name.startswith("._"):
                continue
            key = f"{b}/{p.name}"
            out.append({"file": str(p.relative_to(PROJECT / "data")), "root": "data", "label": int(gen != "real"),
                        "gen": gen, "source": "faces", "split": _split(key)})
    return out


def _open(e: dict):
    import io
    if "#" in e["file"]:
        rel, row = e["file"].split("#")
        if not hasattr(_PQ, "cache"):
            _PQ.cache = _Parquet()
        return ft.open_image(io.BytesIO(_PQ.cache.get(rel, int(row))))
    return ft.open_image(PROJECT / "data" / e["file"])


def grid_crop(img, r: int, c: int):
    """One of the 9 overlapping half-size crops aidetect.Detector.check scores for the region map."""
    w, h = img.size
    cw, ch = max(1, int(w * 0.5)), max(1, int(h * 0.5))
    x, y = int((w - cw) * c / 2), int((h - ch) * r / 2)
    return img.crop((x, y, x + cw, y + ch))


def _views(e: dict, levels: list) -> np.ndarray:
    img = _open(e)
    if levels[0].startswith("crop"):  # region-map views: a random grid crop (of the reel-quality frame at test time)
        rng = random.Random("crop" + e["file"])
        if levels[0] == "crop_reel":
            img = ad.LEVELS["reel"](img)
        views = [grid_crop(img, rng.randrange(3), rng.randrange(3)) for _ in levels]
        if levels[0] != "crop_reel":
            views = [ad.degrade(v, rng) for v in views]
    elif levels[0].startswith("aug"):
        rng = random.Random(e["file"])  # same degradations on every rerun
        views = [ad.degrade(img, rng) for _ in levels]
    else:
        views = [ad.LEVELS[k](img) for k in levels]
    return np.stack([ad.clip_input(v) for v in views]).transpose(0, 3, 1, 2)


def embed(entries: list, split: str, backbone, workers: int = 6, batch: int = 16):
    """Decode + degrade on a thread pool (PIL releases the GIL), CLIP on the GPU, in chunks saved as they finish."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    levels = {"train": [f"aug{k}" for k in range(TRAIN_VIEWS)], "val": ["reel"],
              "traincrop": ["crop0"], "testcrop": ["crop_reel"]}.get(split, list(ad.LEVELS))
    FEATS.mkdir(parents=True, exist_ok=True)
    np.save(FEATS / f"{split}_levels.npy", np.array(levels))
    n_chunks = (len(entries) + CHUNK - 1) // CHUNK
    t0, done_here = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for c in range(n_chunks):
            dest = FEATS / f"{split}_{c:04d}.npy"
            if dest.exists():
                continue
            items = entries[c * CHUNK:(c + 1) * CHUNK]
            arrays = pool.map(lambda e: _views(e, levels), items)
            embs, buf = [], []
            for a in arrays:
                buf.append(a)
                if len(buf) == batch:
                    x = torch.from_numpy(np.stack(buf))
                    embs.append(backbone(x.reshape(-1, *x.shape[2:])).reshape(len(buf), len(levels), -1).astype(np.float16))
                    buf = []
            if buf:
                x = torch.from_numpy(np.stack(buf))
                embs.append(backbone(x.reshape(-1, *x.shape[2:])).reshape(len(buf), len(levels), -1).astype(np.float16))
            tmp = FEATS / f"{split}_{c:04d}.part"
            with open(tmp, "wb") as fh:
                np.save(fh, np.concatenate(embs))
            tmp.rename(dest)
            done_here += 1
            rate = (time.time() - t0) / done_here
            print(f"  {split}: chunk {c + 1}/{n_chunks} ({min((c + 1) * CHUNK, len(entries))} images, "
                  f"{rate:.0f} s/chunk, ~{rate * (n_chunks - c - 1) / 60:.0f} min left)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--test-cap", type=int, default=10000, help="Defactify test images to embed (stable subsample)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if MANIFEST.exists():
        entries = json.loads(MANIFEST.read_text())["images"]
    else:
        entries = defactify_entries() + local_sets()
        # Stable subsample of the (large) Defactify test split.
        test = [e for e in entries if e["source"] == "defactify" and e["split"] == "test"]
        test.sort(key=lambda e: hashlib.md5(e["file"].encode()).hexdigest())
        drop = {e["file"] for e in test[args.test_cap:]}
        entries = [e for e in entries if e["file"] not in drop]
        def order(e):  # file order, so each worker reads every parquet row group once
            f, _, row = e["file"].partition("#")
            return (f, int(row or 0))
        entries.sort(key=order)
        MANIFEST.write_text(json.dumps({"images": entries}))
    by = {}
    for e in entries:
        by.setdefault(e["split"], []).append(e)
    for s, es in by.items():
        gens = {}
        for e in es:
            gens[e["gen"]] = gens.get(e["gen"], 0) + 1
        print(f"{s}: {len(es)} images  {dict(sorted(gens.items()))}", flush=True)
    if args.manifest_only:
        return

    backbone = ad.Backbone(ft.pick_device(None))
    for s in ("val", "test", "train"):
        embed(by[s], s, backbone, workers=args.workers)
    # Region-map views: one random grid crop for a stable subset of train / test images.
    for s, base, n in (("traincrop", "train", CROP_TRAIN), ("testcrop", "test", CROP_TEST)):
        sub = crop_subset(by[base], n)
        (FEATS / f"{s}_files.json").write_text(json.dumps([e["file"] for e in sub]))
        embed(sub, s, backbone, workers=args.workers)
    print("FEATURES DONE", flush=True)


if __name__ == "__main__":
    main()

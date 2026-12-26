#!/usr/bin/env python3
"""
FID / KID tester for images produced by GANs or diffusion models.

Compares one or more folders of generated images against a folder of real
reference images (or a cached .npz of reference statistics) using
Inception-V3 pool3 features (2048-d).

  FID  (Frechet Inception Distance)  - lower is better, 0 = identical distributions
  KID  (Kernel Inception Distance)   - unbiased, more reliable with < ~10k images
  CMMD (CLIP Maximum Mean Discrepancy, Jayasumana et al. 2024) - CLIP ViT-L/14@336 embeddings,
       RBF-kernel MMD; no Gaussian assumption, unbiased in N, tracks human judgement better

Examples
--------
  # Basic: one generated folder vs. real images
  python fid_tester.py --real data/real --fake out/diffusion

  # Compare several models at once, cache the real stats for reuse
  python fid_tester.py --real data/real --fake out/stylegan out/ddpm out/sdxl \
      --save-real-stats real_stats.npz

  # Reuse cached reference stats (FID only; KID needs raw features)
  python fid_tester.py --real real_stats.npz --fake out/ddpm --no-kid

  # Machine-readable output
  python fid_tester.py --real data/real --fake out/ddpm --json results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import linalg

RAW_EXTS = {".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf", ".orf", ".rw2",
            ".pef", ".srw", ".x3f", ".3fr", ".iiq", ".rwl", ".erf", ".kdc", ".mrw"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".bmp", ".dib", ".tif", ".tiff", ".gif",
            ".heic", ".heif", ".hif", ".avif", ".jp2", ".j2k", ".jpx", ".ico", ".icns", ".tga", ".ppm",
            ".pgm", ".pbm", ".pnm", ".pfm", ".dds", ".psd", ".pcx", ".sgi", ".rgb", ".qoi", ".im",
            ".xbm", ".eps", ".blp", ".ftex", ".gbr", ".msp", ".wmf", ".emf"} | RAW_EXTS

try:  # HEIC / HEIF (iPhone photos) support for Pillow
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


def open_image(src) -> "Image.Image":
    """
    Decode almost any image (path, bytes or file object) into an 8-bit RGB PIL image:
    JPEG/PNG/WebP/AVIF/HEIC/TIFF/GIF/PSD/JPEG 2000/camera RAW/16-bit/float/CMYK...
    EXIF rotation is applied, animations use their first frame, and transparency
    is composited onto white.
    """
    import io
    from PIL import Image, ImageOps

    name = str(getattr(src, "name", src if isinstance(src, (str, Path)) else ""))
    if Path(name).suffix.lower() in RAW_EXTS:
        import rawpy
        data = src.read() if hasattr(src, "read") else None
        with (rawpy.imread(io.BytesIO(data)) if data is not None else rawpy.imread(str(src))) as raw:
            return Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))

    img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA", "La", "RGBa", "PA"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def image_size(path: Path) -> tuple[int, int]:
    """Cheap size probe (reads headers only, except for RAW files)."""
    from PIL import Image, ImageOps
    if path.suffix.lower() in RAW_EXTS:
        return open_image(path).size
    with Image.open(path) as img:
        w, h = img.size
        orient = img.getexif().get(0x0112, 1) if hasattr(img, "getexif") else 1
    return (h, w) if orient in (5, 6, 7, 8) else (w, h)


# --------------------------------------------------------------------------- #
# Metric math (pure numpy, no torch needed)
# --------------------------------------------------------------------------- #
def feature_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of an (N, D) feature matrix."""
    feats = np.asarray(feats, dtype=np.float64)
    return feats.mean(axis=0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """
    FID = ||mu1 - mu2||^2 + Tr(S1 + S2 - 2 * sqrt(S1 @ S2))
    """
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError("Mean/covariance shapes of the two distributions differ")

    diff = mu1 - mu2
    with np.errstate(all="ignore"):
        covmean = linalg.sqrtm(sigma1 @ sigma2)  # SciPy >= 1.16 dropped the `disp` kwarg
    if not np.isfinite(covmean).all():
        # Singular product (common with few samples): regularise the diagonal.
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"sqrtm has large imaginary part: {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real

    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def kernel_inception_distance(real: np.ndarray, fake: np.ndarray, n_subsets: int = 100,
                              subset_size: int = 1000, seed: int = 0) -> tuple[float, float]:
    """
    Unbiased MMD^2 with polynomial kernel k(x,y) = (x.y / d + 1)^3, averaged
    over random subsets. Returns (mean, std). Same formulation as
    Binkowski et al. 2018 / clean-fid.
    """
    rng = np.random.default_rng(seed)
    d = real.shape[1]
    m = min(subset_size, len(real), len(fake))
    if m < 2:
        raise ValueError("KID needs at least 2 images per set")
    scores = []
    for _ in range(n_subsets):
        x = fake[rng.choice(len(fake), m, replace=False)].astype(np.float64)
        y = real[rng.choice(len(real), m, replace=False)].astype(np.float64)
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) + (kyy.sum() - np.trace(kyy))) / (m * (m - 1)) \
            - 2 * kxy.mean()
        scores.append(mmd)
    return float(np.mean(scores)), float(np.std(scores))


CMMD_SIGMA, CMMD_SCALE = 10.0, 1000.0  # google-research/cmmd distance.py


def rbf_kernel_mean(x: np.ndarray, y: np.ndarray, sigma: float = CMMD_SIGMA, chunk: int = 4096) -> float:
    """Mean of the Gaussian RBF kernel exp(-|x-y|^2 / 2 sigma^2) over all (x, y) pairs, diagonal included."""
    gamma = 1.0 / (2 * sigma ** 2)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    xn, yn = (x * x).sum(1), (y * y).sum(1)
    total = 0.0
    for i in range(0, len(x), chunk):
        for j in range(0, len(y), chunk):
            d2 = xn[i:i + chunk, None] + yn[None, j:j + chunk] - 2 * x[i:i + chunk] @ y[j:j + chunk].T
            total += np.exp(-gamma * d2).sum()
    return float(total / (len(x) * len(y)))


def cmmd(ref: np.ndarray, emb: np.ndarray, ref_kernel_mean: float | None = None) -> float:
    """
    CMMD (Jayasumana et al. 2024, "Rethinking FID"): 1000 x the minimum-variance (biased) MMD^2
    between unit-norm CLIP ViT-L/14@336 embeddings with a Gaussian RBF kernel, sigma = 10.
    Mirrors google-research/cmmd. Lower is better, 0 = identical sets.
    ref_kernel_mean: cached rbf_kernel_mean(ref, ref) for large reference sets.
    """
    kxx = rbf_kernel_mean(ref, ref) if ref_kernel_mean is None else ref_kernel_mean
    return CMMD_SCALE * (kxx + rbf_kernel_mean(emb, emb) - 2 * rbf_kernel_mean(ref, emb))


# --------------------------------------------------------------------------- #
# Feature extraction (torch)
# --------------------------------------------------------------------------- #
def pick_device(requested: str | None):
    import torch
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class InceptionFeatures:
    """
    Wraps an Inception-V3 that maps uint8-range images to 2048-d pool3 features.

    Prefers the TF-ported FID weights from `pytorch-fid` (the ones used in the
    original FID paper), so scores are comparable with published numbers.
    Falls back to torchvision ImageNet weights, which give *internally
    consistent* but not paper-comparable scores.
    """

    def __init__(self, device):
        import torch
        self.device = device
        try:
            from pytorch_fid.inception import InceptionV3
            block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
            self.model = InceptionV3([block]).to(device).eval()
            self.backend = "pytorch-fid (TF FID weights, paper-comparable)"
            self._official = True
        except ImportError:
            from torchvision.models import inception_v3, Inception_V3_Weights
            net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
            net.fc = torch.nn.Identity()
            self.model = net.to(device).eval()
            self.backend = "torchvision ImageNet weights (NOT paper-comparable)"
            self._official = False

    def __call__(self, batch):
        """batch: float tensor (B,3,H,W) in [0,1]."""
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            batch = batch.to(self.device)
            if self._official:
                # pytorch-fid resizes to 299 and normalises to [-1,1] internally
                out = self.model(batch)[0]
                return out.squeeze(-1).squeeze(-1).cpu().numpy()
            batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            return self.model((batch - mean) / std).cpu().numpy()


CLIP_MODEL = "openai/clip-vit-large-patch14-336"
CLIP_RES = 336


def clip_preprocess(img) -> np.ndarray:
    """google-research/cmmd io_util: centre square crop, PIL bicubic resize to 336, scale to [0, 1]. HWC float32."""
    from PIL import Image
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((CLIP_RES, CLIP_RES), Image.BICUBIC)
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


class ClipFeatures:
    """
    OpenAI CLIP ViT-L/14@336px image embeddings (768-d, unit norm), the model CMMD is defined on.
    Same weights as the official implementation (scenic loads the OpenAI checkpoint), via Hugging Face.
    """

    def __init__(self, device):
        import torch
        from transformers import CLIPVisionModelWithProjection
        self.device = device
        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL).to(device).eval()
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        self.backend = f"CLIP ViT-L/14@336px ({CLIP_MODEL})"

    def __call__(self, batch):
        """batch: float tensor (B,3,336,336) in [0,1], from clip_preprocess."""
        import torch
        with torch.no_grad():
            x = (batch.to(self.device) - self.mean) / self.std
            e = self.model(pixel_values=x).image_embeds.float()
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def clip_available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def extract_clip_features(files: list, clip, batch_size: int = 32, workers: int = 0,
                          progress=None, desc: str = "images") -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, Dataset

    files = [Path(f) for f in files]

    class ClipImages(Dataset):
        def __len__(self):
            return len(files)

        def __getitem__(self, i):
            try:
                return torch.from_numpy(clip_preprocess(open_image(files[i]))).permute(2, 0, 1)
            except Exception as e:
                raise ValueError(f"Could not read image {files[i]}: {e}") from e

    loader = DataLoader(ClipImages(), batch_size=batch_size, num_workers=workers)
    total = len(loader)
    if progress is None:
        try:
            from tqdm import tqdm
            loader = tqdm(loader, desc=f"  {desc} (CLIP)", unit="batch", leave=False)
        except ImportError:
            pass
    out = []
    for i, batch in enumerate(loader):
        out.append(clip(batch))
        if progress:
            progress(i + 1, total)
    return np.concatenate(out, axis=0)


def list_images(folder: Path, limit: int | None = None) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files[:limit] if limit else files


def extract_features(folder: Path, extractor: InceptionFeatures, batch_size: int,
                     resize: int | None, limit: int | None, workers: int,
                     progress=None) -> np.ndarray:
    """progress: optional callback(done_batches, total_batches)."""
    return extract_file_features(list_images(folder, limit), extractor, batch_size, resize, workers,
                                 progress, desc=Path(folder).name)


def extract_file_features(files: list, extractor, batch_size: int = 50, resize: int | None = None,
                          workers: int = 0, progress=None, desc: str = "images") -> np.ndarray:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    files = [Path(f) for f in files]

    class ImageFolderFlat(Dataset):
        def __len__(self):
            return len(files)

        def __getitem__(self, i):
            try:
                img = open_image(files[i])
            except Exception as e:
                raise ValueError(f"Could not read image {files[i]}: {e}") from e
            if resize:
                # Bicubic matches what most papers use when downsampling
                img = img.resize((resize, resize), Image.BICUBIC)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

    if resize is None:
        sizes = {image_size(f) for f in files}
        if len(sizes) > 1:
            # Inception sees 299x299 regardless, so this is what it would get anyway.
            resize = 299
            print(f"  note: {desc} has mixed image sizes; resizing all to 299x299 (use --resize to choose)")

    loader = DataLoader(ImageFolderFlat(), batch_size=batch_size, num_workers=workers)
    total = len(loader)
    if progress is None:
        try:
            from tqdm import tqdm
            loader = tqdm(loader, desc=f"  {desc}", unit="batch", leave=False)
        except ImportError:
            pass

    out = []
    for i, batch in enumerate(loader):
        out.append(extractor(batch))
        if progress:
            progress(i + 1, total)
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
# FID of real images that are NOT in the reference, vs the FFHQ-256 reference, at N images
# (FID Lab measurements; 10k from the dgm-eval comparison). The bias shrinks roughly like 1/N,
# so a perfect generator cannot score below this at that N.
FID_FLOOR = ((100, 100.6), (300, 56.0), (1000, 21.6), (10000, 2.1))


def fid_floor(n: int) -> float:
    """Approximate FID a perfect generator gets with n images (log-log interpolation, ~1/N beyond)."""
    pts = FID_FLOOR
    if n <= pts[0][0]:
        return pts[0][1] * pts[0][0] / max(n, 1)
    for (n0, f0), (n1, f1) in zip(pts, pts[1:]):
        if n <= n1:
            t = (np.log(n) - np.log(n0)) / (np.log(n1) - np.log(n0))
            return float(np.exp(np.log(f0) + t * (np.log(f1) - np.log(f0))))
    return pts[-1][1] * pts[-1][0] / n


def interpret_fid(fid: float, n: int | None = None) -> str:
    """Rule-of-thumb verdict. The bands are for >=10k images; with n images the expected
    small-sample bias (fid_floor(n) - fid_floor(10000)) is subtracted first."""
    adj = fid if n is None or n >= 10000 else fid - (fid_floor(n) - fid_floor(10000))
    if adj < 5:
        verdict = "excellent (near-indistinguishable distribution)"
    elif adj < 15:
        verdict = "good (state-of-the-art range for many datasets)"
    elif adj < 50:
        verdict = "fair (visible artifacts / missing modes likely)"
    elif adj < 150:
        verdict = "poor"
    else:
        verdict = "very poor (distributions barely overlap)"
    if n is not None and n < 10000:
        verdict += f"; a perfect generator scores ~{fid_floor(n):.0f} at N={n}"
    return verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, type=Path, help="Folder of real images or cached .npz stats")
    ap.add_argument("--fake", required=True, type=Path, nargs="+", help="One or more folders of generated images")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--resize", type=int, default=None, help="Resize all images to NxN before Inception")
    ap.add_argument("--limit", type=int, default=None, help="Use at most N images per folder")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (auto-detected by default)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    ap.add_argument("--no-kid", action="store_true", help="Skip KID computation")
    ap.add_argument("--kid-subsets", type=int, default=100)
    ap.add_argument("--kid-subset-size", type=int, default=1000)
    ap.add_argument("--no-cmmd", action="store_true", help="Skip CMMD (needs `pip install transformers`)")
    ap.add_argument("--save-real-stats", type=Path, default=None, help="Write real mu/sigma/features to .npz")
    ap.add_argument("--json", type=Path, default=None, help="Write results to a JSON file")
    ap.add_argument("--record", action="store_true", help="Save this run to the FID Lab history (app.py)")
    ap.add_argument("--name", default=None, help="Run name shown in FID Lab history (with --record)")
    ap.add_argument("--no-bench", action="store_true", help="Skip scoring against FFHQ / CelebA-HQ")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    extractor = InceptionFeatures(device)
    print(f"Device: {device}   Backbone: {extractor.backend}")

    # ---- reference statistics -------------------------------------------- #
    real_feats = None
    if args.real.suffix == ".npz":
        data = np.load(args.real)
        mu_r, sig_r = data["mu"], data["sigma"]
        real_feats = data["features"] if "features" in data.files else None
        print(f"Loaded reference stats from {args.real}")
    else:
        print(f"Extracting features: {args.real}")
        real_feats = extract_features(args.real, extractor, args.batch_size, args.resize, args.limit, args.workers)
        mu_r, sig_r = feature_stats(real_feats)
        if args.save_real_stats:
            np.savez_compressed(args.save_real_stats, mu=mu_r, sigma=sig_r, features=real_feats)
            print(f"Saved reference stats to {args.save_real_stats}")

    do_kid = not args.no_kid
    if do_kid and real_feats is None:
        print("Note: cached stats have no raw features; skipping KID.")
        do_kid = False
    clip, real_clip = None, None
    if not args.no_cmmd:
        if args.real.suffix == ".npz":
            print("Note: CMMD needs the real images, not cached stats; skipping CMMD.")
        elif not clip_available():
            print("Note: `pip install transformers` to enable CMMD; skipping it.")
        else:
            clip = ClipFeatures(device)
            print(f"CLIP embeddings: {args.real}")
            real_clip = extract_clip_features(list_images(args.real, args.limit), clip, desc=args.real.name)

    if args.record and args.real.suffix == ".npz":
        ap.error("--record needs --real to be an image folder (the app shows its images)")

    # ---- evaluate each generated set -------------------------------------- #
    results = []
    recorded_sets = []
    for fake_dir in args.fake:
        print(f"Extracting features: {fake_dir}")
        fake_feats = extract_features(fake_dir, extractor, args.batch_size, args.resize, args.limit, args.workers)
        mu_f, sig_f = feature_stats(fake_feats)
        row = {"fake": str(fake_dir), "n_fake": len(fake_feats),
               "fid": frechet_distance(mu_r, sig_r, mu_f, sig_f)}
        if real_feats is not None:
            row["n_real"] = len(real_feats)
        if do_kid:
            # subsets of at most half the smaller set, so the std reflects sampling spread
            m = max(2, min(args.kid_subset_size, min(len(real_feats), len(fake_feats)) // 2))
            row["kid_mean"], row["kid_std"] = kernel_inception_distance(real_feats, fake_feats, args.kid_subsets, m)
        fake_clip = None
        if clip is not None:
            fake_clip = extract_clip_features(list_images(fake_dir, args.limit), clip, desc=fake_dir.name)
            row["cmmd"] = cmmd(real_clip, fake_clip)
        results.append(row)
        if args.record:
            recorded_sets.append({"role": "fake", "path": str(fake_dir.resolve()), "feats": fake_feats,
                                  "clip": fake_clip, "files": list_images(fake_dir, args.limit), "fid": row["fid"],
                                  "kid_mean": row.get("kid_mean"), "kid_std": row.get("kid_std"),
                                  "cmmd": row.get("cmmd")})

    if args.record:
        import store
        store.init()
        real_set = {"role": "real", "path": str(args.real.resolve()), "feats": real_feats, "clip": real_clip,
                    "files": list_images(args.real, args.limit)}
        run_id = store.save_run(args.name, extractor.backend, args.resize, args.limit, [real_set] + recorded_sets)
        print(f"Recorded as run #{run_id} in FID Lab history")

    # ---- report ---------------------------------------------------------- #
    print("\n" + "=" * 78)
    print(f"{'Generated set':<26}{'N':>7}{'FID':>10}{'KID x1e3':>18}{'CMMD':>10}")
    print("-" * 78)
    for r in sorted(results, key=lambda r: r["fid"]):
        kid = f"{r['kid_mean'] * 1e3:7.2f} ± {r['kid_std'] * 1e3:5.2f}" if "kid_mean" in r else "-"
        cm = f"{r['cmmd']:.3f}" if "cmmd" in r else "-"
        print(f"{Path(r['fake']).name[:25]:<26}{r['n_fake']:>7}{r['fid']:>10.2f}{kid:>18}{cm:>10}")
    print("=" * 78)
    for r in results:
        print(f"{Path(r['fake']).name}: {interpret_fid(r['fid'], min(r['n_fake'], len(real_feats)) if real_feats is not None else r['n_fake'])}")

    small = [r for r in results if r["n_fake"] < 2048] + ([{"n_fake": len(real_feats)}] if real_feats is not None and len(real_feats) < 2048 else [])
    if small:
        print("\nWarning: < 2048 images in a set. FID is biased upward with few samples and the"
              "\ncovariance is rank-deficient; trust KID more (CMMD is only slightly biased), and only compare FID at equal N.")
    if "torchvision" in extractor.backend:
        print("\nWarning: using torchvision weights; `pip install pytorch-fid` for paper-comparable FID.")

    # ---- face benchmarks (FFHQ / CelebA-HQ), every set + every image ---- #
    bench_rows = []
    if not args.no_bench:
        import benchmarks as bm
        refs = bm.ready_refs()
        if not refs:
            print("\nFFHQ / CelebA-HQ benchmarks not set up (run: python benchmarks.py setup)")
        elif args.record:
            bm.score_run(run_id, extractor, clip=clip, log=lambda m: None)
            import store
            for st in store.get_run(run_id)["sets"]:
                bench_rows.append((st["label"], st["n"], st["bench"]))
        else:
            folders = ([args.real] if args.real.suffix != ".npz" else []) + list(args.fake)
            for folder in folders:
                X = extract_features(folder, extractor, args.batch_size, bm.RES, args.limit, args.workers)
                C = None
                if clip is not None and any(r.clip is not None for r in refs):
                    C = extract_clip_features(list_images(folder, args.limit), clip, desc=Path(folder).name)
                scores = {}
                for ref in refs:
                    scores[ref.key] = ref.set_scores(X, C)
                    scores[ref.key]["mean_ratio"] = float(ref.ratio(X).mean())
                bench_rows.append((Path(folder).name, len(X), scores))
    if bench_rows:
        names = {"ffhq": "FFHQ", "celebahq": "CelebA-HQ"}
        keys = [k for k in names if any(k in b for _, _, b in bench_rows)]
        nan = float("nan")
        print("\n" + "=" * 96 + "\nFace benchmarks (256x256). Distance: 1.00x = as typical as an average benchmark image")
        print(f"{'Set':<20}{'N':>6}" + "".join(f"{names[k] + ': FID':>17}{'KIDx1e3':>9}{'CMMD':>8}{'dist':>7}" for k in keys))
        print("-" * 96)
        for label, n, b in bench_rows:
            g = lambda k, m: b.get(k, {}).get(m) if b.get(k, {}).get(m) is not None else nan
            print(f"{label[:19]:<20}{n:>6}" + "".join(
                f"{g(k, 'fid'):>17.2f}{g(k, 'kid_mean') * 1e3:>9.2f}{g(k, 'cmmd'):>8.3f}{g(k, 'mean_ratio'):>6.2f}x" for k in keys))
        print("=" * 96)

    if args.json:
        args.json.write_text(json.dumps({"backbone": extractor.backend, "results": results}, indent=2))
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

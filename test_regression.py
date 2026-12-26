"""Regression tests that pin FID Lab's scores for published generative models.

Samples: dgm-eval release (Stein et al., NeurIPS 2023), FFHQ-256, 9 models (GANs, diffusion, VAE).
Their features are cached in data/reference_sets/dgm-eval-ffhq256-features/ (the images themselves
are not kept); 16 sample images are kept to check that the extractors still produce the same features.
Tests skip when the data or the FFHQ benchmark is missing.  Run: python -m pytest test_regression.py
"""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import fid_tester as ft

DATA = Path(__file__).parent / "data" / "reference_sets" / "dgm-eval-ffhq256-features"

# model: (FID@10k, FID@50k, KID x1e3, CMMD) vs the FFHQ benchmark, measured 2026-10-17
PINNED = {
    "efficient-vdvae": (34.586, None, 23.438, 0.4981),
    "insgen": (5.159, None, 0.677, 0.7755),
    "ldm": (8.546, 7.226, 5.858, 0.2482),
    "projected-gan": (5.810, None, 0.669, 1.3710),
    "stylegan-xl": (3.932, 2.435, 0.397, 0.8044),
    "stylegan2-ada": (5.681, 4.352, 1.618, 1.5825),
    "stylenat": (3.872, 2.392, 0.333, 0.3423),
    "styleswin": (4.847, None, 0.741, 0.6148),
    "unleashing": (10.009, None, 5.341, 0.5953),
}
# FID@50k published by the model authors and reproduced by dgm-eval (Stein et al., Appendix A.3)
PUBLISHED = {
    "efficient-vdvae": (None, 34.88), "insgen": (3.31, 3.46), "ldm": (4.98, 8.11),
    "projected-gan": (3.39, 3.46), "stylegan-xl": (2.19, 2.26), "stylegan2-ada": (4.30, 5.30),
    "stylenat": (2.046, 2.11), "styleswin": (2.81, 2.89), "unleashing": (7.12, 9.02),
}


def _skip(msg):
    import pytest
    pytest.skip(msg)


def _cached(model):
    files = sorted(DATA.glob(f"{model}_*.npz"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not files:
        _skip(f"no cached features for {model}")
    with np.load(files[-1]) as d:
        return d["X"].astype(np.float64), d["C"].astype(np.float32)


def _ffhq():
    import benchmarks as bm
    ref = bm.load("ffhq")
    if ref.feats is None or ref.clip is None:
        _skip("FFHQ benchmark not set up (python benchmarks.py setup)")
    return ref


def test_extractors_reproduce_pinned_features():
    exp = DATA / "fixture_expected.npz"
    if not exp.is_file():
        _skip("fixture features missing")
    with np.load(exp) as d:
        names, X0, C0 = list(d["names"]), d["X"], d["C"]
    files = [DATA / "fixture_images" / n for n in names]
    dev = ft.pick_device(None)
    X = ft.extract_file_features(files, ft.InceptionFeatures(dev), resize=256, desc="fixture")
    rel = np.linalg.norm(X - X0, axis=1) / np.linalg.norm(X0, axis=1)
    assert rel.max() < 1e-3, f"Inception features drifted (max rel. diff {rel.max():.2e})"
    if ft.clip_available():
        C = ft.extract_clip_features(files, ft.ClipFeatures(dev), desc="fixture")
        cos = (C * C0).sum(1)
        assert cos.min() > 0.9999, f"CLIP embeddings drifted (min cosine {cos.min():.6f})"


def test_model_scores_match_pinned_values():
    ref = _ffhq()
    for model, (fid10, fid50, kid, cm) in PINNED.items():
        X, C = _cached(model)
        s = ref.set_scores(X[:10000], C)
        assert abs(s["fid"] - fid10) < 0.05, (model, s["fid"], fid10)
        assert abs(s["kid_mean"] * 1e3 - kid) < 0.05 + 0.02 * kid, (model, s["kid_mean"] * 1e3, kid)
        assert abs(s["cmmd"] - cm) < 0.01, (model, s["cmmd"], cm)
        if fid50 is not None and len(X) >= 50000:
            f50 = ft.frechet_distance(ref.mu, ref.sigma, *ft.feature_stats(X[:50000]))
            assert abs(f50 - fid50) < 0.05, (model, f50, fid50)


def test_fid_agrees_with_published_benchmarks():
    ref = _ffhq()
    ours, paper = [], []
    for model, (_, fid50, _, _) in PINNED.items():
        X, _ = _cached(model)
        ours.append(ref.set_scores(X[:10000])["fid"])
        paper.append(PUBLISHED[model][1])
        if fid50 is not None and len(X) >= 50000:
            f50 = ft.frechet_distance(ref.mu, ref.sigma, *ft.feature_stats(X[:50000]))
            nearest = min(abs(f50 - p) for p in PUBLISHED[model] if p is not None)
            assert nearest < 1.0, f"{model}: FID@50k {f50:.2f} is far from published {PUBLISHED[model]}"
    rho = spearmanr(ours, paper)[0]
    assert rho > 0.9, f"model ranking disagrees with dgm-eval (Spearman {rho:.2f})"


def test_reproduces_dgm_eval_with_their_real_images():
    # Against dgm-eval's own real FFHQ-256 images (instead of FID Lab's FFHQ reference), FID@50k should
    # match the numbers dgm-eval published; measured gap 2026-10-17 was <= 0.12 for all four models.
    real = DATA / "real_70000.npy"
    if not real.is_file():
        _skip("dgm-eval real features missing")
    mu, sigma = ft.feature_stats(np.load(real).astype(np.float64))
    for model in ("stylenat", "stylegan-xl", "stylegan2-ada", "ldm"):
        X, _ = _cached(model)
        if len(X) < 50000:
            _skip(f"{model}: 50k features missing")
        f50 = ft.frechet_distance(mu, sigma, *ft.feature_stats(X[:50000]))
        assert abs(f50 - PUBLISHED[model][1]) < 0.2, (model, f50, PUBLISHED[model][1])


def test_real_images_reach_the_floor():
    ref = _ffhq()
    idx = np.random.default_rng(1).choice(len(ref.feats), 10000, replace=False)
    fid = ft.frechet_distance(ref.mu, ref.sigma, *ft.feature_stats(ref.feats[idx].astype(np.float64)))
    assert abs(fid - ft.fid_floor(10000)) < 0.3, fid


def test_interpretation_accounts_for_sample_size():
    assert ft.interpret_fid(3.9, 10000).startswith("excellent")       # StyleNAT @10k
    assert ft.interpret_fid(34.6, 10000).startswith("fair")           # Efficient-VDVAE @10k
    assert ft.interpret_fid(23.0, 1000).startswith("excellent")       # ~ real images @1k
    assert ft.interpret_fid(23.0, None).startswith("fair")            # same number, N unknown
    floors = [ft.fid_floor(n) for n in (50, 100, 300, 1000, 5000, 10000, 70000)]
    assert all(a > b for a, b in zip(floors, floors[1:]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

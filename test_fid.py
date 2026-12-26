"""Sanity tests for the metric math (FID, KID, CMMD) and storage. Run: python -m pytest test_fid.py  (or python test_fid.py)"""
import numpy as np

from fid_tester import feature_stats, frechet_distance, kernel_inception_distance


def test_identical_distributions_give_zero():
    x = np.random.default_rng(0).normal(size=(5000, 16))
    mu, sig = feature_stats(x)
    assert abs(frechet_distance(mu, sig, mu, sig)) < 1e-6


def test_closed_form_for_isotropic_gaussians():
    # N(0, I) vs N(m, s^2 I) in d dims: FID = |m|^2 + d(1 - s)^2
    d = 8
    mu1, s1 = np.zeros(d), np.eye(d)
    mu2, s2 = np.full(d, 0.5), 4 * np.eye(d)
    expected = d * 0.25 + d * (1 - 2) ** 2
    assert np.isclose(frechet_distance(mu1, s1, mu2, s2), expected)


def test_fid_increases_with_shift():
    rng = np.random.default_rng(1)
    real = rng.normal(size=(4000, 32))
    near = rng.normal(0.1, 1, size=(4000, 32))
    far = rng.normal(1.0, 1, size=(4000, 32))
    r = feature_stats(real)
    assert frechet_distance(*r, *feature_stats(near)) < frechet_distance(*r, *feature_stats(far))


def test_kid_near_zero_for_same_distribution_and_positive_for_shift():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2000, 64)), rng.normal(size=(2000, 64))
    c = rng.normal(0.5, 1, size=(2000, 64))
    same, _ = kernel_inception_distance(a, b, n_subsets=20, subset_size=500)
    diff, _ = kernel_inception_distance(a, c, n_subsets=20, subset_size=500)
    assert abs(same) < 0.01 and diff > 10 * abs(same)


def test_benchmark_reference_typicality_and_memorisation():
    import tempfile
    from pathlib import Path
    import benchmarks as bm

    rng = np.random.default_rng(3)
    bench = rng.normal(size=(6000, 16)) @ rng.normal(size=(16, 16))  # correlated "benchmark" features
    mu, sig = feature_stats(bench)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "b.npz"
        np.savez(path, mu=mu, sigma=sig, features=bench.astype(np.float16))
        orig = bm.path_for
        bm.path_for = lambda key: path
        try:
            ref = bm.Reference("test")
        finally:
            bm.path_for = orig
    same = rng.normal(size=(3000, 16)) @ np.linalg.cholesky(sig).T + mu
    assert abs(ref.ratio(same).mean() - 1) < 0.05          # in-distribution: ~1.0x typical
    assert ref.ratio(same + 3 * np.sqrt(np.diag(sig))).mean() > 3  # shifted: clearly farther
    idx, sim = ref.nearest(bench[[10, 500]])                # exact copies are found
    assert list(idx) == [10, 500] and np.all(sim > 0.999)
    assert ref.set_scores(same)["fid"] < ref.set_scores(same + 1.0)["fid"]



def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _official_cmmd(x, y, sigma=10.0, scale=1000.0):
    """google-research/cmmd distance.mmd, written out in numpy (float64)."""
    gamma = 1 / (2 * sigma ** 2)
    k = lambda a, b: np.exp(-gamma * ((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T)).mean()
    return scale * (k(x, x) + k(y, y) - 2 * k(x, y))


def test_cmmd_matches_official_formula_and_is_zero_for_identical_sets():
    from fid_tester import cmmd, rbf_kernel_mean
    rng = np.random.default_rng(4)
    a = _unit(rng.normal(size=(300, 768)))
    b = _unit(a + rng.normal(0, 0.02, a.shape))
    c = _unit(rng.normal(size=(200, 768)))
    assert abs(cmmd(a, a)) < 1e-9
    for y in (b, c):
        assert np.isclose(cmmd(a, y), _official_cmmd(a, y), rtol=1e-9, atol=1e-12)
        assert np.isclose(cmmd(a, y, rbf_kernel_mean(a, a)), cmmd(a, y), rtol=1e-12)  # cached reference term
    assert 0 < cmmd(a, b) < cmmd(a, c)
    assert np.isclose(rbf_kernel_mean(a, c, chunk=64), rbf_kernel_mean(a, c), rtol=1e-12)  # chunking is exact


def test_kid_single_full_subset_equals_unbiased_mmd():
    # n_subsets=1 with subset = whole set is the plain unbiased MMD^2 (clean-fid / Binkowski et al.)
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(400, 32)), rng.normal(0.2, 1, size=(400, 32))
    d, m = x.shape[1], len(x)
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    ref = ((kxx.sum() - np.trace(kxx)) + (kyy.sum() - np.trace(kyy))) / (m * (m - 1)) - 2 * kxy.mean()
    ours, _ = kernel_inception_distance(x, y, n_subsets=1, subset_size=m)
    assert np.isclose(ours, ref, rtol=1e-12)


def test_store_migrates_databases_without_cmmd_columns():
    import sqlite3
    import tempfile
    from pathlib import Path
    import store
    with tempfile.TemporaryDirectory() as d:
        old_db, old_feats = store.DB, store.FEATS
        store.DB, store.FEATS = Path(d) / "h.db", Path(d) / "f"
        try:
            con = sqlite3.connect(store.DB)
            con.executescript(store.SCHEMA.replace("    cmmd       REAL,\n", ""))
            con.close()
            store.init()
            con = sqlite3.connect(store.DB)
            for table in ("sets", "bench_scores"):
                assert "cmmd" in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
            con.close()
        finally:
            store.DB, store.FEATS = old_db, old_feats


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

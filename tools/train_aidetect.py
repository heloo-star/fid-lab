"""Train the AI-image detector head on CLIP embeddings from tools/aidetect_data.py and measure it honestly.

Writes data/vision_models/aidetect.pt and aidetect_eval.json:
  per level (clean / reel / heavy): AUC, accuracy, false-alarm rate on real photos, catch rate per generator
  unseen generators: retrained without each generator in turn, then its catch rate (how a new generator would fare)

usage: .venv/bin/python -I tools/train_aidetect.py [--epochs 30]
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import aidetect as ad  # noqa: E402

DATA = PROJECT / "data" / "aidetect_data"
FEATS = DATA / "features"
DOMAIN_WEIGHT = {"scenes": 0.75, "faces": 0.25}


def load(split):
    entries = json.loads((DATA / "manifest.json").read_text())["images"]
    files = FEATS / f"{split}_files.json"
    if files.exists():  # crop splits: a subset of another split, in file order
        keep = set(json.loads(files.read_text()))
        entries = [e for e in entries if e["file"] in keep]
    else:
        entries = [e for e in entries if e["split"] == split]
    chunks = sorted(p for p in FEATS.glob(f"{split}_[0-9]*.npy") if not p.name.startswith("._"))
    X = np.concatenate([np.load(p) for p in chunks]).astype(np.float32)
    assert len(X) == len(entries), f"{split}: {len(X)} embeddings for {len(entries)} images (run aidetect_data.py)"
    levels = list(np.load(FEATS / f"{split}_levels.npy"))
    y = np.array([e["label"] for e in entries], np.float32)
    gen = np.array([e["gen"] for e in entries])
    dom = np.array(["faces" if e["source"] == "faces" else "scenes" for e in entries])
    src = np.array([e["source"] for e in entries])
    return X, y, gen, dom, src, levels


def weights(y, dom):
    """Real and generated carry equal weight inside each domain; domains weighted by DOMAIN_WEIGHT."""
    w = np.zeros(len(y), np.float32)
    for d, dw in DOMAIN_WEIGHT.items():
        for lab in (0, 1):
            m = (dom == d) & (y == lab)
            if m.any():
                w[m] = dw * 0.5 / m.sum()
    return w * len(y)


def train(X, y, w, kind, epochs, seed=0, log=True):
    torch.manual_seed(seed)
    head = ad.make_head(kind)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, yt, wt = map(torch.from_numpy, (X, y, w))
    n = len(Xt)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * ((n + 511) // 512))
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                head(Xt[idx]).squeeze(-1), yt[idx], reduction="none") * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if log and (ep + 1) % 10 == 0:
            print(f"    epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    head.eval()
    return head


def logits(head, X):
    with torch.no_grad():
        return head(torch.from_numpy(X)).squeeze(-1).numpy()


def auc(score, y):
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def fit_temperature(z, y):
    best, best_t = 1e9, 1.0
    for t in np.exp(np.linspace(np.log(0.25), np.log(8), 80)):
        p = 1 / (1 + np.exp(-z / t))
        nll = -np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def report(p, y, gen, src, thr):
    pred = p >= thr
    out = {"auc": auc(p, y), "accuracy": float((pred == (y == 1)).mean()),
           "balanced_accuracy": float(0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())),
           "false_alarm_on_real": {}, "caught_per_generator": {}}
    for s in sorted(set(src[y == 0])):
        m = (y == 0) & (src == s)
        out["false_alarm_on_real"][s] = {"rate": float(pred[m].mean()), "n": int(m.sum())}
    for g in sorted(set(gen[y == 1])):
        m = gen == g
        out["caught_per_generator"][g] = {"rate": float(pred[m].mean()), "n": int(m.sum())}
    return out


def evidence_reference(n=300):
    """Median of each evidence number on held-out real vs AI images at reel quality, for the UI's 'typical' hints."""
    import aidetect_data as D
    entries = [e for e in json.loads((DATA / "manifest.json").read_text())["images"] if e["split"] == "val" and e["source"] != "faces"]
    rng = np.random.default_rng(0)
    out = {}
    for lab, name in ((0, "real"), (1, "ai")):
        pick = [entries[i] for i in rng.permutation([i for i, e in enumerate(entries) if e["label"] == lab])[:n]]
        pick.sort(key=lambda e: (e["file"].split("#")[0], int(e["file"].split("#")[1]) if "#" in e["file"] else 0))
        stats = [ad.evidence(ad.LEVELS["reel"](D._open(e))) for e in pick]
        for k in ("high_freq_share", "spectral_peaks", "noise_flat_share", "noise_unevenness"):
            out.setdefault(k, {})[name] = float(np.median([x[k] for x in stats]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    Xtr, ytr, gtr, dtr, str_, _ = load("train")
    Xva, yva, gva, dva, sva, lv = load("val")
    Xte, yte, gte, dte, ste, lt = load("test")
    V = Xtr.shape[1]
    # Training rows: every degraded view, plus one grid crop per image of a subset (so the region map is trained too).
    Xc, yc, gc, dc, _, _ = load("traincrop")
    Xtr_f = np.concatenate([Xtr.reshape(-1, Xtr.shape[-1]), Xc[:, 0]])
    ytr_f, gtr_f, dtr_f = (np.concatenate([np.repeat(a, V), b]) for a, b in ((ytr, yc), (gtr, gc), (dtr, dc)))
    w = weights(ytr_f, dtr_f)
    print(f"train {len(Xtr)} images x {V} views + {len(Xc)} crops, val {len(Xva)}, test {len(Xte)}", flush=True)

    # Pick the head on validation (reel level).
    reel = lv.index("reel")
    heads = {}
    for kind in ("linear", "mlp"):
        print(f"  training {kind} head", flush=True)
        h = train(Xtr_f, ytr_f, w, kind, args.epochs)
        heads[kind] = (h, auc(logits(h, Xva[:, reel]), yva))
        print(f"  {kind}: val AUC (reel) {heads[kind][1]:.4f}", flush=True)
    kind = max(heads, key=lambda k: heads[k][1])
    head = heads[kind][0]

    # Calibrate on validation: one temperature over all levels; threshold 0.5 on the calibrated score.
    zva = np.concatenate([logits(head, Xva[:, k]) for k in range(len(lv))])
    T = fit_temperature(zva, np.tile(yva, len(lv)))
    thr = 0.5
    prob = lambda X: 1 / (1 + np.exp(-logits(head, X) / T))  # noqa: E731

    results = {"head": kind, "temperature": T, "threshold": thr, "val_auc_reel": {k: v[1] for k, v in heads.items()},
               "levels": {}, "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
    for k, lvl in enumerate(lt):
        results["levels"][lvl] = report(prob(Xte[:, k]), yte, gte, ste, thr)
        r = results["levels"][lvl]
        print(f"  test {lvl:>5}: AUC {r['auc']:.3f}  acc {r['accuracy']:.3f}  balanced {r['balanced_accuracy']:.3f}", flush=True)

    # Region map: single half-size crops of reel-quality test frames.
    Xq, yq, gq, _, sq, _ = load("testcrop")
    results["regions_reel"] = report(prob(Xq[:, 0]), yq, gq, sq, thr)
    r = results["regions_reel"]
    print(f"  test crops: AUC {r['auc']:.3f}  balanced {r['balanced_accuracy']:.3f}", flush=True)

    # Unseen generators: drop one generator from training, score it on test (reel level).
    unseen = {}
    rt = lt.index("reel")
    for g in ("sd2.1", "sdxl", "sd3", "dalle3", "midjourney6", "flux-face", "stylegan2-face"):
        keep = gtr_f != g
        h = train(Xtr_f[keep], ytr_f[keep], weights(ytr_f[keep], dtr_f[keep]), kind, args.epochs, log=False)
        zt = logits(h, Xte[:, rt]) / T
        pg = 1 / (1 + np.exp(-zt))
        m = gte == g
        real = yte == 0
        unseen[g] = {"caught": float((pg[m] >= thr).mean()), "auc_vs_real": auc(np.r_[pg[m], pg[real]],
                     np.r_[np.ones(m.sum()), np.zeros(real.sum())]), "n": int(m.sum())}
        print(f"  unseen {g:>15}: caught {unseen[g]['caught']:.3f}  AUC {unseen[g]['auc_vs_real']:.3f}", flush=True)
    results["unseen_generators_reel"] = unseen
    print("  evidence reference (val, reel quality)...", flush=True)
    results["evidence_reference"] = evidence_reference()

    sources = json.loads((DATA / "sources.json").read_text()) if (DATA / "sources.json").exists() else {}
    torch.save({"kind": kind, "state": head.state_dict(), "temperature": T, "threshold": thr,
                "trained": time.strftime("%Y-%m-%d"), "sources": list(sources)}, ad.HEAD_PATH)
    ad.EVAL_PATH.write_text(json.dumps(results, indent=1))
    print(f"Saved {ad.HEAD_PATH} and {ad.EVAL_PATH.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

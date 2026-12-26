"""
Train the Recognize tab's "everyday objects" detector on data/vision_data/everyday.json (tools/everyday_data.py).

Starts from torchvision's COCO Faster R-CNN MobileNetV3-Large FPN (fast enough for live video) and fine-tunes
the whole network on the everyday vocabulary. Checkpoints go to data/vision_models/everyday_train/ (resumable);
the finished model is data/vision_models/everyday.pth, which vision.py picks up on its next start.

  .venv/bin/python tools/train_everyday.py [--epochs 8] [--batch 8]   # rerun the same command to resume
  tools/train_everyday.sh                                         # the same, restarting every 800 steps (Apple GPUs)
  .venv/bin/python tools/train_everyday.py --eval-only          # accuracy of everyday.pth on the held-out images

Accuracy is AP at IoU 0.5 per class on the held-out 5%, written to data/vision_models/everyday_eval.json
alongside the AP of the app's two stock COCO detectors for the classes they also know. vision.py uses these
numbers to decide, per class, which detector's boxes the Recognize tab shows.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "vision_data"
MODELS = ROOT / "data" / "vision_models"
WORK = MODELS / "everyday_train"
FINAL = MODELS / "everyday.pth"
EVAL = MODELS / "everyday_eval.json"
# Every batch has the same shape: MPS compiles and caches a graph per input shape, and with free-sized
# images that cache grew past 30 GB within an epoch. Images are scaled (randomly, when training) and
# padded onto a fixed square canvas, and the model's own resize is pinned to it.
CANVAS = 704
TRAIN_LONG_SIDE = (448, 704)
APP_MIN_SIZE, APP_MAX_SIZE = 640, 704  # camera frames in the app: long side ~704, like the training images
FILL = (0.485, 0.456, 0.406)  # ImageNet mean: padding is neutral after the model normalises

# everyday class -> COCO labels that mean the same thing (for the comparison with the stock detector)
COCO_SAME = {"cell phone": ["cell phone"], "bottle": ["bottle"], "water bottle": ["bottle"], "cup / mug": ["cup"],
             "drinking glass": ["wine glass", "cup"], "laptop": ["laptop"], "keyboard": ["keyboard"],
             "computer mouse": ["mouse"], "monitor": ["tv"], "remote": ["remote"], "book": ["book"],
             "backpack": ["backpack"], "handbag": ["handbag"], "scissors": ["scissors"]}


def build_model(n_classes: int, min_size=CANVAS, max_size=CANVAS):
    """Always built from the COCO weights (cached locally): that also gives the frozen batch norms the checkpoints use."""
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    torch.hub.set_dir(str(MODELS))
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
                                          weights_backbone=None, trainable_backbone_layers=6,
                                          min_size=min_size, max_size=max_size, box_detections_per_img=100)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, n_classes + 1)
    return m


class Set(torch.utils.data.Dataset):
    def __init__(self, items, train: bool):
        self.items, self.train = items, train
        if train:
            from torchvision.transforms import ColorJitter
            self.jitter = ColorJitter(0.3, 0.3, 0.3, 0.03)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(DATA / it["file"]).convert("RGB")
        boxes = np.array([b[:4] for b in it["boxes"]], np.float32).reshape(-1, 4)
        labels = np.array([b[4] + 1 for b in it["boxes"]], np.int64)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img.height)
        if self.train:
            img = self.jitter(img)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes[:, [0, 2]] = img.width - boxes[:, [2, 0]]
        # scale onto the fixed canvas (random size and position when training)
        long_side = random.uniform(*TRAIN_LONG_SIDE) if self.train else CANVAS
        s = long_side / max(img.size)
        w, h = max(1, round(img.width * s)), max(1, round(img.height * s))
        img = img.resize((w, h), Image.BILINEAR)
        ox = random.randint(0, CANVAS - w) if self.train else 0
        oy = random.randint(0, CANVAS - h) if self.train else 0
        x = torch.tensor(FILL).view(3, 1, 1).repeat(1, CANVAS, CANVAS)
        x[:, oy:oy + h, ox:ox + w] = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)
        boxes = boxes * s + np.array([ox, oy, ox, oy], np.float32)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
        return x, {"boxes": torch.from_numpy(boxes[keep]).reshape(-1, 4), "labels": torch.from_numpy(labels[keep])}


def _collate(b):
    return tuple(zip(*b))


class RepeatFactorSampler(torch.utils.data.Sampler):
    """LVIS-style repeat factor sampling: images with rare classes (keys, wallets) are seen more often
    per epoch, by sqrt(typical class count / that class's count), rounded stochastically."""

    def __init__(self, items, n_classes: int):
        per = np.zeros(n_classes)
        for it in items:
            for c in {b[4] for b in it["boxes"]}:
                per[c] += 1
        typical = np.median(per[per > 0])
        rc = np.sqrt(typical / np.maximum(per, 1)).clip(1)
        self.rf = np.array([max(rc[b[4]] for b in it["boxes"]) for it in items])
        self.epoch_len = int(self.rf.sum())

    def __len__(self):
        return self.epoch_len

    def __iter__(self):
        reps = np.floor(self.rf) + (np.random.rand(len(self.rf)) < self.rf - np.floor(self.rf))
        idx = np.repeat(np.arange(len(self.rf)), reps.astype(int))
        np.random.shuffle(idx)
        return iter(idx[: self.epoch_len].tolist())


def _ap(scores, hits, n_gt) -> float:
    """VOC-style all-point average precision."""
    if n_gt == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    o = np.argsort(-np.asarray(scores))
    tp = np.asarray(hits, float)[o]
    fp = 1 - tp
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    prec = np.concatenate([[0], prec, [0]])
    rec = np.concatenate([[0], rec, [1]])
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))


def _iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


@torch.no_grad()
def evaluate(model, items, classes, device, label_map=None) -> dict:
    """AP@0.5 per everyday class. With label_map (model label -> list of everyday classes) a different
    detector's outputs are scored on the everyday classes it shares."""
    model.eval()
    det = {c: ([], []) for c in range(len(classes))}
    n_gt = np.zeros(len(classes), int)
    loader = torch.utils.data.DataLoader(Set(items, False), batch_size=8, num_workers=4, collate_fn=_collate)
    for xs, ts in loader:
        outs = model([x.to(device) for x in xs])
        for o, t in zip(outs, ts):
            gb, gl = t["boxes"].numpy(), t["labels"].numpy() - 1
            pb, ps, pl = (o[k].cpu().numpy() for k in ("boxes", "scores", "labels"))
            if label_map is None:
                preds = [(b, s, l - 1) for b, s, l in zip(pb, ps, pl)]
            else:
                preds = [(b, s, c) for b, s, l in zip(pb, ps, pl) for c in label_map.get(int(l), [])]
            for c in range(len(classes)):
                g = gb[gl == c]
                n_gt[c] += len(g)
                p = sorted([(s, b) for b, s, cc in preds if cc == c], key=lambda t: -t[0])
                used = np.zeros(len(g), bool)
                for s, b in p:
                    hit = False
                    if len(g):
                        ious = _iou(b[None], g)[0]
                        j = int(np.argmax(np.where(used, -1, ious)))
                        if ious[j] >= 0.5 and not used[j]:
                            used[j] = hit = True
                    det[c][0].append(float(s))
                    det[c][1].append(hit)
    aps = {classes[c]: _ap(*det[c], n_gt[c]) for c in range(len(classes))}
    good = [v for v in aps.values() if not math.isnan(v)]
    return {"per_class": aps, "map50": float(np.mean(good)) if good else 0.0, "n_gt": dict(zip(classes, n_gt.tolist()))}


def compare_coco(items, classes, device, accurate=False) -> dict:
    """AP of a stock COCO detector (the app's "fast" or "accurate" model) on the everyday classes it also knows."""
    from torchvision.models import detection as D
    torch.hub.set_dir(str(MODELS))
    if accurate:
        w = D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        m = D.fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=0.05, min_size=640, max_size=1140).to(device)
    else:
        w = D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        m = D.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.05).to(device)
    names = w.meta["categories"]
    lm = {}
    for ec, coco in COCO_SAME.items():
        for cn in coco:
            lm.setdefault(names.index(cn), []).append(classes.index(ec))
    r = evaluate(m, items, classes, device, lm)  # all held-out images, so false alarms count the same for every model
    return {c: r["per_class"][c] for c in COCO_SAME}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--steps-per-run", type=int, default=0,
                    help="save and exit (code 3) after this many steps; rerun to continue. MPS keeps a compiled graph per "
                         "data-dependent shape and never frees them, so long runs on Apple GPUs need restarting")
    args = ap.parse_args()

    import fid_tester as ft
    device = ft.pick_device(None)
    man = json.loads((DATA / "everyday.json").read_text())
    classes = man["classes"]
    train = [it for it in man["images"] if it["split"] == "train"]
    val = [it for it in man["images"] if it["split"] == "val"]
    print(f"{len(classes)} classes, {len(train)} training / {len(val)} held-out images, on {device}")

    if not args.eval_only:
        model = build_model(len(classes)).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
        loader = torch.utils.data.DataLoader(Set(train, True), batch_size=args.batch, drop_last=True,
                                             sampler=RepeatFactorSampler(train, len(classes)),
                                             num_workers=args.workers, collate_fn=_collate, persistent_workers=True)
        total, warm = args.epochs * len(loader), 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        start, skip = 0, 0
        WORK.mkdir(parents=True, exist_ok=True)
        last = WORK / "last.pth"
        if last.is_file():
            ck = torch.load(last, map_location="cpu")
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            # saved mid-epoch: carry on with that epoch's remaining steps; saved at an epoch's end: the next epoch
            start, skip = (ck["epoch"], ck["step"]) if ck.get("step") else (ck["epoch"] + 1, 0)
            print(f"Resuming at epoch {start + 1}, step {skip}")
        done = 0
        for ep in range(start, args.epochs):
            model.train()
            t0, run = time.time(), None
            for i, (xs, ts) in enumerate(loader, start=skip if ep == start else 0):
                if i >= len(loader):
                    break
                xs = [x.to(device) for x in xs]
                ts = [{k: v.to(device) for k, v in t.items()} for t in ts]
                losses = model(xs, ts)
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    print("  non-finite loss, batch skipped")
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                sched.step()
                run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
                if i % 100 == 0:
                    print(f"  epoch {ep + 1}/{args.epochs} step {i}/{len(loader)} loss {run:.3f} "
                          f"lr {sched.get_last_lr()[0]:.4f}", flush=True)
                done += 1
                stop = args.steps_per_run and done >= args.steps_per_run and i + 1 < len(loader)
                if i % 500 == 499 or stop:  # so stopping mid-epoch loses minutes, not the epoch
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                "epoch": ep, "step": i + 1}, last)
                if stop:
                    print(f"  saved at epoch {ep + 1} step {i + 1}; exiting so the next run starts with fresh memory", flush=True)
                    sys.exit(3)
            r = evaluate(model, val, classes, device)
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"epoch {ep + 1}: held-out mAP@0.5 {r['map50']:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                        "map50": r["map50"]}, last)
        torch.save({"state_dict": model.state_dict(), "classes": classes, "min_size": APP_MIN_SIZE, "max_size": APP_MAX_SIZE,
                    "arch": "fasterrcnn_mobilenet_v3_large_fpn", "sources": man.get("sources", []),
                    "trained_images": len(train)}, FINAL)
        print(f"Saved {FINAL}")

    ck = torch.load(FINAL, map_location="cpu")
    model = build_model(len(classes))
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    r = evaluate(model, val, classes, device)
    r["coco_detector"] = compare_coco(val, classes, device)
    r["coco_accurate"] = compare_coco(val, classes, device, accurate=True)
    r["held_out_images"] = len(val)
    EVAL.write_text(json.dumps(r, indent=1))
    print(f"\nHeld-out mAP@0.5: {r['map50']:.3f}\n{'class':>15}  everyday  COCO fast  COCO accurate")
    for c in classes:
        f, a = r["coco_detector"].get(c), r["coco_accurate"].get(c)
        print(f"{c:>15}  {r['per_class'][c]:8.3f}" + ("" if f is None else f"  {f:9.3f}  {a:13.3f}"))


if __name__ == "__main__":
    main()

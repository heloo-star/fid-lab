"""
Build the "everyday objects" detection dataset used by the Recognize tab's second detector.

Things people usually have around them (phones, water bottles, keys, wallets, glasses, earbuds, ...).
COCO only covers some of these, so boxes are pulled from two public datasets and merged into one vocabulary:

  Open Images V7   boxes for 600 classes (Google, CC BY 4.0), images from the CVDF S3 mirror
  LVIS v1          1,203 classes on COCO 2017 images (CC BY 4.0), incl. keys, wallets, water bottles, earphones

Images are capped per class (rarest classes are filled first), resized to at most 800 px and written to
data/vision_data/images/; the boxes go to data/vision_data/everyday.json. Train with tools/train_everyday.py.

  .venv/bin/python tools/everyday_data.py [--per-class 800] [--workers 32]

The annotation files it reads (download once, ~2.8 GB):
  data/vision_data/openimages/meta/oidv7-class-descriptions-boxable.csv
  data/vision_data/openimages/meta/{validation,test}-annotations-bbox.csv, oidv6-train-annotations-bbox.csv
  data/vision_data/lvis/lvis_v1_{train,val}.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "vision_data"
OI = OUT / "openimages" / "meta"
LVIS = OUT / "lvis"
IMAGES = OUT / "images"
MANIFEST = OUT / "everyday.json"
MAX_SIDE = 800

# name shown in the app: (Open Images display names, LVIS category names)
VOCAB = {
    "cell phone":     (["Mobile phone"], ["cellular_telephone"]),
    "water bottle":   ([], ["water_bottle", "thermos_bottle"]),
    "bottle":         (["Bottle"], ["bottle", "wine_bottle", "beer_bottle"]),
    "cup / mug":      (["Coffee cup", "Mug"], ["cup", "mug", "teacup", "Dixie_cup"]),
    "drinking glass": (["Wine glass"], ["glass_(drink_container)", "wineglass", "shot_glass", "flute_glass"]),
    "can":            (["Tin can"], ["can", "beer_can"]),
    "laptop":         (["Laptop"], ["laptop_computer"]),
    "tablet":         (["Tablet computer"], []),
    "keyboard":       (["Computer keyboard"], ["computer_keyboard"]),
    "computer mouse": (["Computer mouse"], ["mouse_(computer_equipment)"]),
    "monitor":        (["Computer monitor"], ["monitor_(computer_equipment) computer_monitor"]),
    "remote":         (["Remote control"], ["remote_control"]),
    "headphones":     (["Headphones"], ["earphone", "headset"]),
    "watch":          (["Watch"], ["watch"]),
    "glasses":        (["Glasses"], ["spectacles"]),
    "sunglasses":     (["Sunglasses"], ["sunglasses"]),
    "keys":           ([], ["key"]),
    "wallet":         ([], ["wallet"]),
    "pen / pencil":   (["Pen"], ["pen", "pencil", "marker"]),
    "book":           (["Book"], ["book", "notebook", "paperback_book", "booklet"]),
    "backpack":       (["Backpack"], ["backpack"]),
    "handbag":        (["Handbag"], ["handbag", "shoulder_bag", "clutch_bag", "tote_bag"]),
    "hat":            (["Hat", "Sun hat", "Fedora", "Cowboy hat"], ["hat", "baseball_cap", "cowboy_hat", "sunhat", "dress_hat"]),
    "shoe":           (["Footwear"], ["shoe"]),
    "camera":         (["Camera"], ["camera"]),
    "scissors":       (["Scissors"], ["scissors"]),
    "plastic bag":    (["Plastic bag"], ["plastic_bag", "grocery_bag", "shopping_bag"]),
    "tissues":        (["Paper towel"], ["tissue_paper", "paper_towel"]),
    "towel":          (["Towel"], ["towel", "bath_towel", "hand_towel"]),
    "lamp":           (["Lamp"], ["lamp", "table_lamp"]),
    "pillow":         (["Pillow"], ["pillow"]),
    "blanket":        ([], ["blanket"]),
    "plate":          (["Plate"], ["plate", "paper_plate"]),
    "power outlet":   (["Power plugs and sockets"], ["wall_socket"]),
    "trash can":      (["Waste container"], ["trash_can"]),
    "box":            (["Box"], ["box", "carton"]),
}
CLASSES = list(VOCAB)


def _openimages() -> dict:
    """{key: {"url", "boxes": [[x1, y1, x2, y2 (0-1), cls]]}} from the Open Images box CSVs."""
    mids = {}
    with open(OI / "oidv7-class-descriptions-boxable.csv", newline="") as f:
        for row in csv.reader(f):
            mids[row[1]] = row[0]
    wanted = {mids[n]: CLASSES.index(c) for c, (oi, _) in VOCAB.items() for n in oi}
    images, dropped = {}, set()
    for fname, split in (("oidv6-train-annotations-bbox.csv", "train"), ("validation-annotations-bbox.csv", "validation"),
                         ("test-annotations-bbox.csv", "test")):
        p = OI / fname
        if not p.is_file():
            print(f"  missing {p.name}, skipped", file=sys.stderr)
            continue
        with open(p, newline="") as f:
            r = csv.reader(f)
            head = next(r)
            col = {k: i for i, k in enumerate(head)}
            for row in r:
                cls = wanted.get(row[col["LabelName"]])
                if cls is None:
                    continue
                key = f"oi_{row[col['ImageID']]}"
                # group boxes cover several objects at once and drawings aren't what a camera sees
                if row[col["IsGroupOf"]] == "1" or row[col["IsDepiction"]] == "1":
                    dropped.add(key)
                    continue
                im = images.setdefault(key, {"url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{row[col['ImageID']]}.jpg",
                                             "boxes": []})
                im["boxes"].append([float(row[col["XMin"]]), float(row[col["YMin"]]),
                                    float(row[col["XMax"]]), float(row[col["YMax"]]), cls])
        print(f"  open images {split}: {len(images)} images so far")
    for k in dropped:
        images.pop(k, None)
    return images


def _lvis() -> dict:
    images = {}
    for fname in ("lvis_v1_train.json", "lvis_v1_val.json"):
        p = LVIS / fname
        if not p.is_file():
            print(f"  missing {p.name}, skipped", file=sys.stderr)
            continue
        d = json.loads(p.read_text())
        by_name = {c["name"]: c["id"] for c in d["categories"]}
        wanted = {by_name[n]: CLASSES.index(c) for c, (_, lv) in VOCAB.items() for n in lv}
        meta = {im["id"]: im for im in d["images"]}
        for a in d["annotations"]:
            cls = wanted.get(a["category_id"])
            if cls is None:
                continue
            im = meta[a["image_id"]]
            x, y, w, h = a["bbox"]
            if w < 2 or h < 2:
                continue
            e = images.setdefault(f"lvis_{im['id']}", {"url": im["coco_url"], "boxes": []})
            e["boxes"].append([x / im["width"], y / im["height"], (x + w) / im["width"], (y + h) / im["height"], cls])
        print(f"  lvis {fname}: {len(images)} images so far")
    return images


def _select(cands: dict, per_class: int) -> list[str]:
    """Fill the rarest classes first, so common ones (books, shoes) don't crowd out keys and wallets."""
    by_cls = defaultdict(list)
    for k, im in cands.items():
        for c in {b[4] for b in im["boxes"]}:
            by_cls[c].append(k)
    for ks in by_cls.values():
        ks.sort(key=lambda k: hashlib.md5(k.encode()).hexdigest())  # stable shuffle
    count, chosen = defaultdict(int), {}
    for c in sorted(by_cls, key=lambda c: len(by_cls[c])):
        for k in by_cls[c]:
            if count[c] >= per_class:
                break
            if k in chosen:
                continue
            chosen[k] = True
            for cc in {b[4] for b in cands[k]["boxes"]}:
                count[cc] += 1
    for c in range(len(CLASSES)):
        print(f"  {CLASSES[c]:>15}: {len(by_cls[c]):>7} available, {count[c]:>5} images chosen")
    return list(chosen)


def _fetch(key: str, url: str) -> tuple[int, int] | None:
    dest = IMAGES / f"{key}.jpg"
    if dest.is_file():
        with Image.open(dest) as im:
            return im.size
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
    except Exception:
        return None
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    tmp = dest.with_suffix(".part")
    img.save(tmp, "JPEG", quality=90)
    tmp.replace(dest)
    return img.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=800)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    print("Reading annotations")
    cands = {**_openimages(), **_lvis()}
    print(f"{len(cands)} candidate images; choosing up to {args.per_class} per class")
    keys = _select(cands, args.per_class)

    IMAGES.mkdir(parents=True, exist_ok=True)
    out, failed = [], 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (k, size) in enumerate(zip(keys, pool.map(lambda k: _fetch(k, cands[k]["url"]), keys))):
            if size is None:
                failed += 1
            else:
                w, h = size
                boxes = [[round(x1 * w, 1), round(y1 * h, 1), round(x2 * w, 1), round(y2 * h, 1), c]
                         for x1, y1, x2, y2, c in cands[k]["boxes"]]
                # about 5% of images are held out to measure accuracy
                split = "val" if int(hashlib.md5(k.encode()).hexdigest(), 16) % 20 == 0 else "train"
                out.append({"file": f"images/{k}.jpg", "width": w, "height": h, "split": split, "boxes": boxes})
            if (i + 1) % 500 == 0:
                print(f"  downloaded {i + 1}/{len(keys)} ({failed} failed)", flush=True)
    MANIFEST.write_text(json.dumps({"classes": CLASSES, "sources": ["Open Images V7", "LVIS v1"], "images": out}))
    print(f"Wrote {MANIFEST} with {len(out)} images ({failed} downloads failed)")


if __name__ == "__main__":
    main()

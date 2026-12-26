"""
Add Objects365 images to the "everyday objects" dataset (data/vision_data/everyday.json, tools/everyday_data.py).

The classes the everyday detector is worst at (keys, wallets, power outlets, books, shoes, bottles) are thin or
unevenly labelled in Open Images and LVIS. Objects365 v2 (365 classes, CC BY 4.0) has all of them, and unlike LVIS
every image is labelled for every class, so a bottle with no box really means there is no bottle. Its tarballs
are streamed and filtered without being stored: the 80k-image val split is 17.5 GB, the 1.7M-image train split ~190 GB.

Objects365 classes that straddle two everyday classes ("Glasses" covers sunglasses, "Moniter/TV" covers TVs), crowd
boxes and pictures-of-things are painted out with the training fill colour rather than mislabelled or left as
background. Images are picked rarest class first, resized to at most 800 px and appended to everyday.json
(earlier entries from the same split are replaced, so rerunning is safe; a backup of the manifest is kept).
Val-split images are held out at the usual 5%; train-split images are all used for training, so the held-out
set stays the same and scores before and after adding them are comparable.

  .venv/bin/python tools/objects365_data.py [--split val|train] [--workers 6] [--no-merge]
  .venv/bin/python tools/objects365_data.py --split train --merge-only   # after a --no-merge run

--no-merge leaves everyday.json alone (the entries wait in objects365/<split>_entries.json), for use while
train_everyday.py is running: it rereads the manifest each time it restarts.

Annotations (download once): data/vision_data/objects365/zhiyuan_objv2_{val,train}.json (270 MB; 5.5 GB, read
streaming with ijson into train_compact.json, since loading it whole needs ~25 GB of memory)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "vision_data"
O365 = OUT / "objects365"
IMAGES = OUT / "images"
MANIFEST = OUT / "everyday.json"
MAX_SIDE = 800
URL = "https://dorc.ks3-cn-beijing.ksyuncs.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/"
PREFIX = {"val": "o365_", "train": "o365t_"}  # image ids repeat across the two splits
PAINT = (124, 116, 104)  # train_everyday.py's FILL (ImageNet mean)

# everyday class -> Objects365 names (spelled as in the annotation file); covers every class Objects365 has,
# so all of them are labelled in the images taken
VOCAB = {
    "cell phone": ["Cell Phone"], "water bottle": ["Flask"], "bottle": ["Bottle"], "cup / mug": ["Cup"],
    "drinking glass": ["Wine Glass"], "can": ["Canned"], "laptop": ["Laptop"], "tablet": ["Tablet"],
    "keyboard": ["Keyboard"], "computer mouse": ["Mouse"], "remote": ["Remote"],
    "headphones": ["Head Phone", "earphone"], "watch": ["Watch"], "keys": ["Key"], "wallet": ["Wallet/Purse"],
    "pen / pencil": ["Pen/Pencil", "Marker"], "book": ["Book"], "backpack": ["Backpack"],
    "handbag": ["Handbag/Satchel"], "hat": ["Hat"],
    "shoe": ["Sneakers", "Other Shoes", "Leather Shoes", "Boots", "Sandals", "High Heels", "Slippers"],
    "camera": ["Camera"], "scissors": ["Scissors"], "tissues": ["Tissue"], "towel": ["Towel"], "lamp": ["Lamp"],
    "pillow": ["Pillow"], "plate": ["Plate"], "power outlet": ["Power outlet"], "trash can": ["Trash bin Can"],
    "box": ["Storage box"],
}
AMBIGUOUS = ["Glasses", "Moniter/TV"]  # painted out
CROWD_OK = {"keys"}  # a crowd box of keys is a bunch on a ring: what "keys" means here
# images wanted per class (filled rarest first); the rest come along as the other objects in those images
WANT = {
    "val": {"keys": 10_000, "wallet": 10_000, "water bottle": 10_000, "power outlet": 1200, "book": 1200, "shoe": 1200,
            "bottle": 800},
    # the classes still below ~0.25 AP; the rarest are taken whole
    "train": {"keys": 4000, "wallet": 4000, "water bottle": 3000, "power outlet": 2500, "book": 2500, "shoe": 2500,
              "bottle": 1500, "drinking glass": 1500, "remote": 1200, "pen / pencil": 1200, "backpack": 1200,
              "cup / mug": 1000, "lamp": 1000, "box": 1000},
}


def _annotations(split: str) -> dict:
    """{"images", "annotations", "categories"}, keeping only the categories in VOCAB/AMBIGUOUS; each annotation is
    [image_id, category_id, x, y, w, h, iscrowd, isfake]."""
    src = O365 / f"zhiyuan_objv2_{split}.json"
    if split == "val":
        d = json.loads(src.read_text())
        d["annotations"] = [[a["image_id"], a["category_id"], *a["bbox"], a["iscrowd"], a["isfake"]]
                            for a in d["annotations"]]
        return d
    cache = O365 / "train_compact.json"
    if cache.is_file() and cache.stat().st_mtime > src.stat().st_mtime:
        return json.loads(cache.read_text())
    import ijson
    print(f"  indexing {src.name} (once)", flush=True)
    with open(src, "rb") as f:
        cats = list(ijson.items(f, "categories.item", use_float=True))
    keep = {c["id"] for c in cats if c["name"] in {*sum(VOCAB.values(), []), *AMBIGUOUS}}
    anns, used = [], set()
    with open(src, "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a["category_id"] in keep:
                anns.append([a["image_id"], a["category_id"], *a["bbox"], a["iscrowd"], a["isfake"]])
                used.add(a["image_id"])
    with open(src, "rb") as f:
        images = [{k: im[k] for k in ("id", "width", "height", "file_name")}
                  for im in ijson.items(f, "images.item", use_float=True) if im["id"] in used]
    d = {"categories": cats, "annotations": anns, "images": images}
    cache.write_text(json.dumps(d))
    return d


def _select(d: dict, classes: list[str], want: dict) -> tuple[dict, dict]:
    cat = {c["name"]: c["id"] for c in d["categories"]}
    missing = [n for n in [*sum(VOCAB.values(), []), *AMBIGUOUS] if n not in cat]
    if missing:
        sys.exit(f"Objects365 names not found: {missing}")
    to_cls = {cat[n]: classes.index(c) for c, ns in VOCAB.items() for n in ns}
    paint_ids = {cat[n] for n in AMBIGUOUS}
    crowd_ok = {classes.index(c) for c in CROWD_OK}
    boxes, paint = defaultdict(list), defaultdict(list)
    for im, cid, x, y, w, h, crowd, fake in d["annotations"]:
        c = to_cls.get(cid)
        if cid in paint_ids or (c is not None and ((crowd and c not in crowd_ok) or fake)):
            paint[im].append([x, y, x + w, y + h])
        elif c is not None and w >= 2 and h >= 2:
            boxes[im].append([x, y, x + w, y + h, c])
    by_cls = defaultdict(list)
    for i, bs in boxes.items():
        for c in {b[4] for b in bs}:
            by_cls[c].append(i)
    for ids in by_cls.values():
        ids.sort(key=lambda i: hashlib.md5(str(i).encode()).hexdigest())
    count, chosen = defaultdict(int), set()
    for name in sorted(want, key=lambda n: len(by_cls[classes.index(n)])):
        c = classes.index(name)
        for i in by_cls[c]:
            if count[c] >= want[name]:
                break
            if i in chosen:
                continue
            chosen.add(i)
            for cc in {b[4] for b in boxes[i]}:
                count[cc] += 1
    for c, name in enumerate(classes):
        if count[c] or by_cls[c]:
            print(f"  {name:>15}: {len(by_cls[c]):>6} available, {count[c]:>5} images chosen")
    meta = {im["id"]: im for im in d["images"]}
    return ({i: {"meta": meta[i], "boxes": boxes[i], "paint": paint.get(i, [])} for i in chosen},
            {i: meta[i]["file_name"] for i in chosen})


def _save(dest: Path, raw: bytes, item: dict):
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return
    if item["paint"]:
        draw = ImageDraw.Draw(img)
        for x1, y1, x2, y2 in item["paint"]:
            draw.rectangle([x1, y1, x2, y2], fill=PAINT)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    tmp = dest.with_suffix(".part")
    img.save(tmp, "JPEG", quality=90)
    tmp.replace(dest)


def _patch(split: str, patch: str, wanted: dict[str, int], items: dict) -> list[dict]:
    """Stream one tarball and keep only the wanted images. Already-saved images are reused."""
    pre = PREFIX[split]
    todo = {base: i for base, i in wanted.items() if not (IMAGES / f"{pre}{i}.jpg").is_file()}
    if todo:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(URL + patch + ".tar.gz", timeout=120) as r, \
                        tarfile.open(fileobj=r, mode="r|gz") as tar:
                    for m in tar:
                        i = todo.get(m.name.rsplit("/", 1)[-1])
                        if i is not None and m.isfile():
                            _save(IMAGES / f"{pre}{i}.jpg", tar.extractfile(m).read(), items[i])
                break
            except Exception as e:
                print(f"  {patch}: {e}; retrying", flush=True)
                time.sleep(10 * (attempt + 1))
    res = []
    for base, i in wanted.items():
        p = IMAGES / f"{pre}{i}.jpg"
        if not p.is_file():
            continue
        with Image.open(p) as im:
            w, h = im.size
        s = w / items[i]["meta"]["width"]
        key = f"{pre}{i}"
        held = split == "val" and int(hashlib.md5(key.encode()).hexdigest(), 16) % 20 == 0
        res.append({"file": f"images/{key}.jpg", "width": w, "height": h, "split": "val" if held else "train",
                    "boxes": [[round(x1 * s, 1), round(y1 * s, 1), round(x2 * s, 1), round(y2 * s, 1), c]
                              for x1, y1, x2, y2, c in items[i]["boxes"]]})
    print(f"  {patch}: {len(res)}/{len(wanted)} images", flush=True)
    return res


def _merge(split: str, new: list[dict]):
    man = json.loads(MANIFEST.read_text())
    backup = MANIFEST.with_name(f"everyday.json.bak-{time.strftime('%Y%m%d')}-{split}")
    if not backup.exists():
        shutil.copy(MANIFEST, backup)
    source = f"Objects365 v2 ({split})"
    man["images"] = [e for e in man["images"] if not e["file"].startswith(f"images/{PREFIX[split]}")] + new
    man["sources"] = [s for s in man.get("sources", []) if s != source] + [source]
    MANIFEST.write_text(json.dumps(man))
    print(f"Merged {len(new)} Objects365 {split} images; {MANIFEST.name} now has {len(man['images'])} "
          f"(backup: {backup.name})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "train"], default="val")
    ap.add_argument("--workers", type=int, default=6, help="tarballs downloaded at once")
    ap.add_argument("--no-merge", action="store_true", help="don't touch everyday.json (training is running)")
    ap.add_argument("--merge-only", action="store_true", help="merge the entries a --no-merge run left")
    args = ap.parse_args()
    entries = O365 / f"{args.split}_entries.json"
    if args.merge_only:
        return _merge(args.split, json.loads(entries.read_text()))

    classes = json.loads(MANIFEST.read_text())["classes"]
    print(f"Reading Objects365 {args.split} annotations", flush=True)
    items, files = _select(_annotations(args.split), classes, WANT[args.split])
    by_patch = defaultdict(dict)
    for i, f in files.items():
        _, ver, patch, base = f.split("/")
        # val tarballs are val/images/v1/patchN.tar.gz; train ones are train/patchN.tar.gz
        by_patch[f"val/images/{ver}/{patch}" if args.split == "val" else f"train/{patch}"][base] = i
    print(f"{len(items)} images from {len(by_patch)} tarballs", flush=True)

    IMAGES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        new = [e for es in pool.map(lambda p: _patch(args.split, p, by_patch[p], items), sorted(by_patch)) for e in es]
    entries.write_text(json.dumps(new))
    if args.no_merge:
        print(f"Wrote {len(new)} entries to {entries}; merge later with --split {args.split} --merge-only")
    else:
        _merge(args.split, new)


if __name__ == "__main__":
    main()

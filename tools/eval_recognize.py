"""
Score the Recognize tab's actual object pipeline (vision._combine of a stock COCO detector and the everyday
detector) on the held-out images, in both the "fast" and "accurate" modes. Run after tools/train_everyday.py;
results are added to data/vision_models/everyday_eval.json under "app_pipeline".

  .venv/bin/python tools/eval_recognize.py
"""
import sys, json, torch, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent)); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent)); sys.argv = ["x"]
import train_everyday as T, vision as V
import fid_tester as ft
from torchvision.models import detection as D

def main():
    dev = ft.pick_device(None)
    man = json.loads((T.DATA / "everyday.json").read_text()); classes = man["classes"]
    val = [it for it in man["images"] if it["split"] == "val"]
    ev = T.build_model(len(classes)); ev.load_state_dict(torch.load(T.FINAL, map_location="cpu")["state_dict"]); ev.to(dev).eval()
    ev.roi_heads.score_thresh = 0.05
    torch.hub.set_dir(str(T.MODELS))
    wf, wa = D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1, D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    stock = {"fast": D.fasterrcnn_mobilenet_v3_large_fpn(weights=wf, box_score_thresh=0.05).to(dev).eval(),
             "accurate": D.fasterrcnn_resnet50_fpn_v2(weights=wa, box_score_thresh=0.05, min_size=640, max_size=1140).to(dev).eval()}
    names = wf.meta["categories"]
    cmap = {}
    for ec, cl in T.COCO_SAME.items():
        for cn in cl: cmap.setdefault(cn, []).append(ec)
    res = json.loads(T.EVAL.read_text())

    def run(kind):
        class M(torch.nn.Module):
            def forward(self, xs):
                out = []
                with torch.no_grad():
                    eo, co = ev(xs), stock[kind](xs)
                for e, c in zip(eo, co):
                    E = [{"label": classes[int(l) - 1], "score": float(s), "src": "everyday", "box": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
                         for b, s, l in zip(e["boxes"].cpu(), e["scores"].cpu(), e["labels"].cpu())]
                    C = [{"label": names[int(l)], "score": float(s), "src": kind, "box": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
                         for b, s, l in zip(c["boxes"].cpu(), c["scores"].cpu(), c["labels"].cpu())]
                    bx, sc, lb = [], [], []
                    for d in V._combine(C, E, kind):
                        for L in ([d["label"]] if d["label"] in classes else cmap.get(d["label"], [])[:1]):
                            x, y, w_, h_ = d["box"]; bx.append([x, y, x + w_, y + h_]); sc.append(d["score"]); lb.append(classes.index(L) + 1)
                    out.append({"boxes": torch.tensor(bx).reshape(-1, 4), "scores": torch.tensor(sc), "labels": torch.tensor(lb, dtype=torch.long)})
                return out
        return T.evaluate(M(), val, classes, dev)["per_class"]

    fin = {k: run(k) for k in ("fast", "accurate")}
    hidden = {c for c, v in res["per_class"].items() if v < V.HIDE_BELOW}
    print(f"{'class':>15} {'everyday':>8} {'fast':>6} {'acc':>6} | {'app fast':>8} {'app acc':>8}")
    for c in classes:
        f, a = res["coco_detector"].get(c), res["coco_accurate"].get(c)
        print(f"{c:>15} {res['per_class'][c]:8.3f} {f if f is not None else float('nan'):6.3f} {a if a is not None else float('nan'):6.3f} | {fin['fast'][c]:8.3f} {fin['accurate'][c]:8.3f}" + ("  (hidden)" if c in hidden else ""))
    vis = [c for c in classes if c not in hidden]
    shared = list(T.COCO_SAME)
    for k in fin:
        print(f"app {k}: mean over shown classes {np.mean([fin[k][c] for c in vis]):.3f}, over the 14 COCO-shared {np.mean([fin[k][c] for c in shared]):.3f}")
    print(f"everyday alone: shown {np.mean([res['per_class'][c] for c in vis]):.3f}, shared {np.mean([res['per_class'][c] for c in shared]):.3f}")
    print(f"stock fast alone shared {np.mean([res['coco_detector'][c] for c in shared]):.3f}, stock accurate alone shared {np.mean([res['coco_accurate'][c] for c in shared]):.3f}")
    res["app_pipeline"] = fin
    T.EVAL.write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()

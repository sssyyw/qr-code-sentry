"""Evaluate a checkpoint on a COCO split, overall and per data source.

Images go through the same preprocessing as `qr-code-sentry scan` (area-averaged downscaling to the model
resolution, no tiling), so the numbers describe the detector as shipped.

    qr-code-sentry evaluate --weights train/small/checkpoint_best_total.pth --split test --thresholds 0.3,0.5,0.7
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ..detector import QRDetector


def coco_eval(gt: COCO, dets: list[dict], img_ids: list[int]) -> dict[str, float]:
    if not dets:
        return {"mAP50:95": 0.0, "mAP50": 0.0, "mAP75": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"mAP50:95": ev.stats[0], "mAP50": ev.stats[1], "mAP75": ev.stats[2]}


def pr_at(gt: COCO, dets: list[dict], img_ids: list[int], thr: float, iou: float = 0.5) -> dict[str, float | None]:
    """Greedy matching at a score threshold: precision, recall (None when undefined), false positives per image."""
    tp = fp = n_gt = 0
    by_img = defaultdict(list)
    for d in dets:
        if d["score"] >= thr:
            by_img[d["image_id"]].append(d)
    for i in img_ids:
        gts = [a["bbox"] for a in gt.imgToAnns[i]]
        n_gt += len(gts)
        used = set()
        for d in sorted(by_img[i], key=lambda d: -d["score"]):
            best, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                o = iou_xywh(d["bbox"], g)
                if o > best:
                    best, best_j = o, j
            if best >= iou:
                tp += 1
                used.add(best_j)
            else:
                fp += 1
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / n_gt if n_gt else None,
        "fp_per_image": fp / max(1, len(img_ids)),
    }


def iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qr-code-sentry evaluate", description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default="train/small/checkpoint_best_total.pth")
    ap.add_argument("--dataset", default="datasets/qr_mix")
    ap.add_argument("--split", default="test")
    ap.add_argument("--thresholds", default="0.5", help="comma-separated score thresholds for precision/recall")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="JSON report path (default: next to the weights)")
    a = ap.parse_args(argv)
    thresholds = [float(t) for t in a.thresholds.split(",")]

    split_dir = Path(a.dataset) / a.split
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(split_dir / "_annotations.coco.json"))
    detector = QRDetector(a.weights, threshold=0.01, device=a.device)

    dets: list[dict] = []
    for img in gt.dataset["images"]:
        with Image.open(split_dir / img["file_name"]) as im:
            (found,) = detector.predict([im.convert("RGB")])
        for (x0, y0, x1, y1), s in found:
            dets.append({"image_id": img["id"], "category_id": 1, "score": s, "bbox": [x0, y0, x1 - x0, y1 - y0]})

    groups: dict[str, list[int]] = defaultdict(list)
    for img in gt.dataset["images"]:
        groups["all"].append(img["id"])
        groups[img.get("source", "unknown")].append(img["id"])

    report: dict[str, dict] = {}
    for name, ids in groups.items():
        id_set = set(ids)
        r: dict = {"images": len(ids), "boxes": sum(len(gt.imgToAnns[i]) for i in ids)}
        if r["boxes"]:
            r.update(
                {k: round(v, 4) for k, v in coco_eval(gt, [d for d in dets if d["image_id"] in id_set], ids).items()}
            )
        r["at"] = {
            str(t): {k: None if v is None else round(v, 4) for k, v in pr_at(gt, dets, ids, t).items()}
            for t in thresholds
        }
        report[name] = r

    nan = float("nan")
    header = f"{'source':<12} {'imgs':>5} {'boxes':>6} {'mAP50:95':>9} {'mAP50':>6}"
    print(f"{header} {'thr':>5} {'prec':>6} {'recall':>7} {'FP/img':>7}")
    for name, r in report.items():
        for k, (t, m) in enumerate(r["at"].items()):
            m50_95, m50 = r.get("mAP50:95", nan), r.get("mAP50", nan)
            lead = f"{name:<12} {r['images']:>5} {r['boxes']:>6} {m50_95:>9.3f} {m50:>6.3f}" if k == 0 else " " * 42
            prec, rec = (nan if m[k] is None else m[k] for k in ("precision", "recall"))
            print(f"{lead} {float(t):>5.2f} {prec:>6.3f} {rec:>7.3f} {m['fp_per_image']:>7.3f}")
    out = Path(a.out or Path(a.weights).parent / f"eval_{a.split}.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

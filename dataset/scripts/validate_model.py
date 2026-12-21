# -*- coding: utf-8 -*-
"""用 Ultralytics 在 val 上评估最终权重，并把指标保存为 JSON。

用法:
    python scripts/validate_model.py --weights weights/best.pt
"""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "best.pt"))
    ap.add_argument("--data", default=os.path.join(HERE, "datasets", "neu_det", "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--project", default=os.path.join(HERE, "runs", "val_final"))
    ap.add_argument("--name", default="neu_det_best")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "ultralytics_val_metrics.json"))
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
                  workers=args.workers, conf=0.001, iou=0.6, plots=True,
                  project=args.project, name=args.name, exist_ok=True)
    names = m.names if isinstance(m.names, dict) else {i: n for i, n in enumerate(m.names)}
    box = m.box
    per_class = {}
    for i, cls_id in names.items():
        per_class[str(cls_id)] = {
            "AP50": float(box.ap50[i]),
            "AP50_95": float(box.ap[i]),
            "precision": float(box.p[i]),
            "recall": float(box.r[i]),
        }
    summary = {
        "weights": args.weights,
        "data": args.data,
        "imgsz": args.imgsz,
        "split": "val",
        "val_conf": 0.001,
        "val_iou": 0.6,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "fitness": float(box.fitness()),
        "per_class": per_class,
        "speed_ms": {k: float(v) for k, v in m.speed.items()},
        "results_dict": {k: float(v) for k, v in m.results_dict.items()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("precision", "recall", "mAP50", "mAP50_95", "fitness")}, ensure_ascii=False, indent=2))
    for k, v in per_class.items():
        print(f"{k:<18} AP50={v['AP50']:.4f} AP50-95={v['AP50_95']:.4f}")
    print("saved ->", args.out)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""对 test.py 输出的 VOC XML 结果做端到端评测（与真实标注对比）。

用法:
    python scripts/evaluate_voc.py --gt "dataset/dataset/val/annotations" \
                                   --pred "output/val_xml" \
                                   --out "output/val_metrics.json"

说明: 预测 XML 需带 <confidence> 节点（test.py --save-conf），用于计算 PR 曲线 / AP；
      若没有 confidence，则按文件内顺序赋予递减的置信度（仅作排序用）。
指标: 各类 AP@0.5、AP@0.5:0.95、P/R/F1（按 --conf 阈值），VOC2010+ 全点插值。
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def load_xml(path):
    """返回 (objects, has_confidence)。"""
    root = ET.parse(path).getroot()
    out = []
    has_conf = root.find("object/confidence") is not None
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        bb = obj.find("bndbox")
        box = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        conf = obj.findtext("confidence")
        out.append({"name": name, "bbox": box, "score": float(conf) if conf is not None else 1.0})
    return out, has_conf


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float32)  # (N,4)
    b = np.asarray(b, dtype=np.float32)  # (M,4)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[None, :, 0], b[None, :, 1], b[None, :, 2], b[None, :, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    area_a = np.clip(ax2 - ax1, 0, None) * np.clip(ay2 - ay1, 0, None)
    area_b = np.clip(bx2 - bx1, 0, None) * np.clip(by2 - by1, 0, None)
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-9)


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_class(cls, gt_by_img, pred_by_img, thresholds):
    """返回 cls 在各 IoU 阈值下的 (AP, precision, recall)，以及 TP/FP/FN 统计 @0.5。"""
    gt_imgs = {img: np.asarray(gt_by_img[img][cls], dtype=np.float32).reshape(-1, 4) for img in gt_by_img}
    n_gt = sum(len(v) for v in gt_imgs.values())
    preds = []
    for img, lst in pred_by_img.items():
        for p in lst:
            if p["name"] == cls:
                preds.append((p["score"], img, p["bbox"]))
    preds.sort(key=lambda x: -x[0])

    aps = []
    for thr in thresholds:
        if n_gt == 0:
            aps.append(float("nan"))
            continue
        if len(preds) == 0:
            aps.append(0.0)
            continue
        matched = {img: np.zeros(len(gt_imgs.get(img, [])), dtype=bool) for img in gt_imgs}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for i, (_s, img, box) in enumerate(preds):
            g = gt_imgs.get(img, np.zeros((0, 4), dtype=np.float32))
            if len(g) == 0:
                fp[i] = 1.0
                continue
            ious = iou_matrix(np.asarray([box], dtype=np.float32), g)[0]
            order = np.argsort(-ious)
            hit = False
            for j in order:
                if ious[j] < thr:
                    break
                if not matched[img][j]:
                    matched[img][j] = True
                    hit = True
                    break
            if hit:
                tp[i] = 1.0
            else:
                fp[i] = 1.0
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / n_gt
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        aps.append(voc_ap(rec, prec))

    return aps, n_gt, len(preds)


def evaluate(gt_dir, pred_dir, conf_thr=0.25):
    gt_files = sorted(os.listdir(gt_dir))
    stems = [os.path.splitext(f)[0] for f in gt_files if f.endswith(".xml")]
    gt_by_img = {}
    for f in gt_files:
        if not f.endswith(".xml"):
            continue
        stem = os.path.splitext(f)[0]
        lst, _ = load_xml(os.path.join(gt_dir, f))
        d = defaultdict(list)
        for o in lst:
            d[o["name"]].append(o["bbox"])
        gt_by_img[stem] = d

    pred_by_img = {}
    scores = []
    for stem in stems:
        p = os.path.join(pred_dir, stem + ".xml")
        if os.path.exists(p):
            lst, has_conf = load_xml(p)
            if not has_conf:
                # 若没有 confidence 字段：按文件内顺序递减赋分（仅作排序）
                for i, o in enumerate(lst):
                    o["score"] = 1.0 - i * 1e-6
            pred_by_img[stem] = lst
            scores.extend(o["score"] for o in lst)
        else:
            pred_by_img[stem] = []

    thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    report = {"classes": {}, "thresholds": thresholds, "conf_thr": conf_thr}

    ap50_list, ap5095_list = [], []
    for cls in CLASSES:
        aps, n_gt, n_pred = evaluate_class(cls, gt_by_img, pred_by_img, thresholds)
        ap50 = aps[0]
        ap5095 = float(np.nanmean(aps))
        # 运营阈值下的 P/R (匹配 IoU=0.5)
        preds_cls = []
        for img, lst in pred_by_img.items():
            for o in lst:
                if o["name"] == cls and o["score"] >= conf_thr:
                    preds_cls.append((img, o["bbox"]))
        tp, fp = 0, 0
        matched = {img: np.zeros(len(gt_by_img[img].get(cls, [])), dtype=bool) for img in gt_by_img}
        for img, box in preds_cls:
            g = np.asarray(gt_by_img[img].get(cls, []), dtype=np.float32).reshape(-1, 4)
            if len(g) == 0:
                fp += 1
                continue
            ious = iou_matrix(np.asarray([box], dtype=np.float32), g)[0]
            order = np.argsort(-ious)
            hit = False
            for j in order:
                if ious[j] < 0.5:
                    break
                if not matched[img][j]:
                    matched[img][j] = True
                    hit = True
                    break
            if hit:
                tp += 1
            else:
                fp += 1
        fn = n_gt - tp
        prec = tp / max(tp + fp, 1e-9)
        rec = tp / max(n_gt, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        report["classes"][cls] = {
            "gt_boxes": n_gt,
            "pred_boxes_all": n_pred,
            "pred_boxes_at_conf": len(preds_cls),
            "ap50": None if np.isnan(ap50) else round(ap50, 4),
            "ap50_95": None if np.isnan(ap5095) else round(ap5095, 4),
            "precision_at_conf": round(prec, 4),
            "recall_at_conf": round(rec, 4),
            "f1_at_conf": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
        if not np.isnan(ap50):
            ap50_list.append(ap50)
        if not np.isnan(ap5095):
            ap5095_list.append(ap5095)

    report["map50"] = round(float(np.mean(ap50_list)), 4) if ap50_list else 0.0
    report["map50_95"] = round(float(np.mean(ap5095_list)), 4) if ap5095_list else 0.0
    total_gt = sum(v["gt_boxes"] for v in report["classes"].values())
    total_tp = sum(v["tp"] for v in report["classes"].values())
    total_fp = sum(v["fp"] for v in report["classes"].values())
    total_fn = sum(v["fn"] for v in report["classes"].values())
    prec = total_tp / max(total_tp + total_fp, 1e-9)
    rec = total_tp / max(total_gt, 1)
    report["overall"] = {
        "images": len(stems), "gt_boxes": total_gt, "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "precision_at_conf": round(prec, 4), "recall_at_conf": round(rec, 4),
        "f1_at_conf": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
    }
    return report


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=os.path.join(here, "..", "dataset", "dataset", "val", "annotations"))
    ap.add_argument("--pred", default=os.path.join(here, "output", "val_xml"))
    ap.add_argument("--out", default=os.path.join(here, "output", "val_metrics.json"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    report = evaluate(os.path.abspath(args.gt), os.path.abspath(args.pred), args.conf)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"mAP@0.5      = {report['map50']:.4f}")
    print(f"mAP@0.5:0.95 = {report['map50_95']:.4f}")
    print(f"整体 @conf={args.conf}: P={report['overall']['precision_at_conf']:.4f} R={report['overall']['recall_at_conf']:.4f} F1={report['overall']['f1_at_conf']:.4f} (TP={report['overall']['tp']} FP={report['overall']['fp']} FN={report['overall']['fn']})")
    print(f"{'class':<16}{'AP50':>8}{'AP50:95':>9}{'P':>8}{'R':>8}{'F1':>8}")
    for cls, m in report["classes"].items():
        print(f"{cls:<16}{m['ap50']:>8.4f}{m['ap50_95']:>9.4f}{m['precision_at_conf']:>8.4f}{m['recall_at_conf']:>8.4f}{m['f1_at_conf']:>8.4f}")
    print("saved ->", args.out)


if __name__ == "__main__":
    sys.exit(main())

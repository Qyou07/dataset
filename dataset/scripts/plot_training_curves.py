# -*- coding: utf-8 -*-
"""根据 runs/<name>/results.csv 绘制训练/验证损失与验证指标曲线。

用法:
    python scripts/plot_training_curves.py --csv runs/neu_det_yolo11s/results.csv --out docs/training_curves.png
"""
import argparse
import csv
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for k in rows[0].keys():
        kk = k.strip()
        vals = []
        for r in rows:
            v = r.get(k, r.get(kk, ""))
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        data[kk] = vals
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "runs", "neu_det_yolo11s", "results.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "training_curves.png"))
    ap.add_argument("--best-epoch", type=int, default=158)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load(args.csv)
    ep = d["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)

    ax = axes[0]
    for key, label, color in [
        ("train/box_loss", "train box", "#1f77b4"),
        ("val/box_loss", "val box", "#1f77b4"),
        ("train/cls_loss", "train cls", "#ff7f0e"),
        ("val/cls_loss", "val cls", "#ff7f0e"),
        ("train/dfl_loss", "train dfl", "#2ca02c"),
        ("val/dfl_loss", "val dfl", "#2ca02c"),
    ]:
        if key in d:
            ls = "-" if key.startswith("train") else "--"
            ax.plot(ep, d[key], ls, color=color, linewidth=1.4, label=label, alpha=0.9)
    ax.set_title("Losses (solid: train, dashed: val)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1]
    for key, label, color in [
        ("metrics/precision(B)", "precision", "#9467bd"),
        ("metrics/recall(B)", "recall", "#8c564b"),
        ("metrics/mAP50(B)", "mAP@0.5", "#d62728"),
        ("metrics/mAP50-95(B)", "mAP@0.5:0.95", "#17becf"),
    ]:
        if key in d:
            ax.plot(ep, d[key], linewidth=1.6, color=color, label=label)
    ax.axvline(args.best_epoch, color="gray", linestyle=":", linewidth=1.2)
    best_map = d.get("metrics/mAP50-95(B)", [None])
    if len(best_map) >= args.best_epoch:
        b = best_map[args.best_epoch - 1]
        ax.scatter([args.best_epoch], [b], color="#17becf", zorder=5)
        ax.annotate(f"best epoch {args.best_epoch}\nmAP50-95={b:.4f}", xy=(args.best_epoch, b),
                    xytext=(max(5, args.best_epoch - 78), b + 0.105), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_title("Validation metrics (per epoch)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"NEU-DET YOLO11s training curves  (epochs recorded: {int(max(ep))}; best epoch: {args.best_epoch})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()

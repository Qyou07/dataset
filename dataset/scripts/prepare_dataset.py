# -*- coding: utf-8 -*-
"""将 VOC 格式的 NEU-DET 数据集转换为 Ultralytics YOLO 训练格式。

用法:
    python scripts/prepare_dataset.py \
        --dataset "E:/机器视觉/缺陷检测任务测试/dataset/dataset" \
        --out "datasets/neu_det"
生成:
    <out>/images/train/*.jpg   <out>/images/val/*.jpg
    <out>/labels/train/*.txt   <out>/labels/val/*.txt
    <out>/data.yaml
"""
import argparse
import os
import shutil
import sys
import xml.etree.ElementTree as ET

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLS2ID = {c: i for i, c in enumerate(CLASSES)}


def convert_split(dataset_dir, out_dir, split):
    img_src = os.path.join(dataset_dir, split, "images")
    ann_src = os.path.join(dataset_dir, split, "annotations")
    img_dst = os.path.join(out_dir, "images", split)
    lbl_dst = os.path.join(out_dir, "labels", split)
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)

    xml_files = sorted(f for f in os.listdir(ann_src) if f.lower().endswith(".xml"))
    n_img = 0
    n_box = 0
    n_gray = 0
    for xml_name in xml_files:
        stem = os.path.splitext(xml_name)[0]
        root = ET.parse(os.path.join(ann_src, xml_name)).getroot()
        size = root.find("size")
        w = float(size.findtext("width"))
        h = float(size.findtext("height"))
        depth = int(float(size.findtext("depth", "0") or 0))
        if depth == 1:
            n_gray += 1
        lines = []
        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip()
            if name not in CLS2ID:
                raise ValueError(f"未知类别 {name!r} in {xml_name}")
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            # VOC 坐标映射到像素网格后转为归一化中心点格式
            xmin = max(0.0, min(x1, w))
            ymin = max(0.0, min(y1, h))
            xmax = max(0.0, min(x2, w))
            ymax = max(0.0, min(y2, h))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 1.0 or bh <= 1.0:
                continue
            cx = (xmin + xmax) / 2.0 / w
            cy = (ymin + ymax) / 2.0 / h
            lines.append(f"{CLS2ID[name]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            n_box += 1
        with open(os.path.join(lbl_dst, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        src_img = os.path.join(img_src, stem + ".jpg")
        if not os.path.exists(src_img):
            # 兼容其他扩展名
            for ext in (".png", ".jpeg", ".bmp"):
                if os.path.exists(os.path.join(img_src, stem + ext)):
                    src_img = os.path.join(img_src, stem + ext)
                    break
        dst_img = os.path.join(img_dst, os.path.basename(src_img))
        if not os.path.exists(dst_img):
            shutil.copy2(src_img, dst_img)
        n_img += 1
    print(f"[{split}] 图片 {n_img} 张, 目标框 {n_box} 个, 单通道标注 {n_gray} 张")


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"E:/机器视觉/缺陷检测任务测试/dataset/dataset")
    ap.add_argument("--out", default=os.path.join(here, "datasets", "neu_det"))
    args = ap.parse_args()
    dataset_dir = os.path.abspath(args.dataset)
    out_dir = os.path.abspath(args.out)
    for split in ("train", "val"):
        convert_split(dataset_dir, out_dir, split)
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("# NEU-DET 钢材表面缺陷数据集 (YOLO 格式)\n")
        f.write(f"path: {out_dir.replace(os.sep, '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: 6\n")
        f.write("names:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")
    print("data.yaml ->", yaml_path)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""表面缺陷检测 —— 推理/测试入口。

输入:  test 图片文件夹路径 (--input)
输出:  1) 画好缺陷框与类别的结果图片，保存到 --output-img 指定的文件夹
       2) 与 train/annotations 相同 Pascal VOC 格式的 XML 结果文件，保存到 --output-xml 指定的文件夹

示例:
    python test.py --input "D:/test/images" \
                   --output-img "D:/result/images" \
                   --output-xml "D:/result/xml"

也可以只给一个输出根目录（自动在该目录下生成 images/ 与 xml/）:
    python test.py --input "D:/test/images" --output-dir "D:/result"
"""
import argparse
import os
import sys
import time
from collections import Counter

# Windows + Anaconda 环境下避免 MKL 与 PyTorch 的 OpenMP 运行库冲突（OMP Error #15）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from src.voc_utils import CLASSES, build_voc_xml, save_voc_xml  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# 每个类别一种固定颜色 (BGR)
PALETTE = {
    "crazing": (0, 0, 255),          # 红
    "inclusion": (0, 165, 255),       # 橙
    "patches": (0, 255, 255),         # 黄
    "pitted_surface": (0, 255, 0),    # 绿
    "rolled-in_scale": (255, 128, 0), # 蓝青
    "scratches": (255, 0, 255),       # 品红
}
FALLBACK_COLORS = [(255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 0, 128)]


def imread_unicode(path):
    """支持中文/空格路径的图片读取，返回 (image, 通道数)。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = None
    try:
        import cv2
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        from PIL import Image
        with Image.open(path) as pil:
            rgb = pil.convert("RGB")
            img = np.asarray(rgb)[:, :, ::-1].copy()
    # 原始通道数（用于 VOC depth）
    raw = None
    try:
        import cv2
        raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        raw = None
    if raw is not None:
        depth = 1 if raw.ndim == 2 else int(raw.shape[2])
    else:
        depth = 1
    return img, depth


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = None, None
    try:
        import cv2
        ok, buf = cv2.imencode(ext, img)
    except Exception:
        ok, buf = False, None
    if ok:
        buf.tofile(path)
        return True
    from PIL import Image
    rgb = img[:, :, ::-1] if img.ndim == 3 else img
    Image.fromarray(rgb).save(path)
    return True


def list_images(input_dir):
    files = []
    for root, _dirs, names in os.walk(input_dir):
        for n in names:
            if os.path.splitext(n)[1].lower() in IMG_EXTS:
                files.append(os.path.join(root, n))
    files.sort()
    return files


def draw_detections(img, detections, img_size=None):
    """在图片上绘制检测框、类别名与置信度，返回绘制后的 BGR 图。"""
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    # 输出分辨率与原图一致；根据图片宽度自适应线宽/字号，保证 200x200 小图上文字完整可读
    thickness = 1 if max(h, w) <= 400 else 2
    base_font = max(0.30, min(0.55, w / 600.0))
    for det in detections:
        name = det["name"]
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1 = max(0, min(w - 1, x1)); y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2)); y2 = max(0, min(h - 1, y2))
        color = PALETTE.get(name, FALLBACK_COLORS[sum(map(ord, name)) % len(FALLBACK_COLORS)])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{name} {det.get('confidence', 1.0):.2f}"
        font_scale = base_font
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if tw + 2 > w:  # 标签比图片还宽时缩小字号
            font_scale = max(0.18, font_scale * (w - 2) / float(tw + 2))
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = y1 - 2
        if ty - th - baseline < 0:  # 顶部空间不足时把标签放在框内顶部
            ty = y1 + th + 3
        tx = x1
        if tx + tw + 3 > w:
            tx = max(0, w - tw - 3)
        cv2.rectangle(out, (tx, ty - th - 2), (min(w - 1, tx + tw + 3), min(h - 1, ty + baseline)), color, -1)
        cv2.putText(out, label, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="表面缺陷检测测试脚本：输出带框结果图片 + VOC 格式 XML 检测结果")
    ap.add_argument("--input", "-i", required=True, help="test 图片文件夹路径")
    ap.add_argument("--output-img", default=None, help="检测结果图片输出文件夹")
    ap.add_argument("--output-xml", default=None, help="检测结果 XML 输出文件夹")
    ap.add_argument("--output-dir", default=None, help="输出根目录（未单独指定 output-img/output-xml 时使用，自动生成 images/ 与 xml/）")
    ap.add_argument("--weights", "-w", default=os.path.join(HERE, "weights", "best.pt"),
                    help="模型权重路径，默认 weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.40, help="置信度阈值（默认 0.40：在 val 上按 F1 扫描选出的平衡点，见 README）")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU 阈值")
    ap.add_argument("--imgsz", type=int, default=None, help="推理分辨率，默认使用模型训练分辨率")
    ap.add_argument("--device", default=None, help="推理设备，如 0 / cpu，默认自动")
    ap.add_argument("--batch", type=int, default=4, help="批大小（脚本内部按该大小分块，显存恒定；显存充足可调大，显存紧张调为 1）")
    ap.add_argument("--max-det", type=int, default=300, help="单图最大检测框数")
    ap.add_argument("--save-conf", action="store_true", help="在 XML 的 object 中额外写入 confidence 节点（默认不写，保持与原始标注完全同构）")
    ap.add_argument("--no-draw", action="store_true", help="只输出 XML，不保存结果图片")
    return ap.parse_args()


def main(argv=None):
    args = parse_args(argv)

    input_dir = os.path.abspath(args.input)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"输入文件夹不存在: {input_dir}")
    out_img = args.output_img
    out_xml = args.output_xml
    if out_img is None or out_xml is None:
        root = args.output_dir or os.path.join(HERE, "output", "result")
        out_img = out_img or os.path.join(root, "images")
        out_xml = out_xml or os.path.join(root, "xml")
    out_img = os.path.abspath(out_img)
    out_xml = os.path.abspath(out_xml)
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_xml, exist_ok=True)

    weights = os.path.abspath(args.weights)
    if not os.path.isfile(weights):
        raise SystemExit(f"找不到模型权重: {weights}")

    images = list_images(input_dir)
    if not images:
        print(f"[警告] 输入文件夹中没有图片: {input_dir}")

    from ultralytics import YOLO
    model = YOLO(weights)

    predict_kwargs = dict(stream=True, verbose=False, batch=args.batch, max_det=args.max_det, conf=args.conf)
    if args.iou is not None:
        predict_kwargs["iou"] = args.iou
    if args.imgsz is not None:
        predict_kwargs["imgsz"] = args.imgsz
    if args.device is not None:
        predict_kwargs["device"] = args.device

    t0 = time.time()
    n_boxes = 0
    cls_counter = Counter()
    def _predict_chunks():
        """按 batch 大小手动分块推理。

        注意：当前 Ultralytics 对“图像路径列表”作为 source 时，会把整个列表一次性
        送入网络（warmup 时即按 len(source) 分配显存），图片多时会直接 CUDA OOM。
        手动分块后每个块最多 args.batch 张，显存占用恒定；stream=True 保证逐块产出
        结果并立即释放上一块的中间张量。
        """
        chunk_size = max(1, int(args.batch))
        for start in range(0, len(images), chunk_size):
            chunk = images[start:start + chunk_size]
            yield from model.predict(source=chunk, **predict_kwargs)

    results = _predict_chunks() if images else []
    for i, r in enumerate(results):
        src_path = images[i]
        filename = os.path.basename(src_path)
        stem = os.path.splitext(filename)[0]
        h, w = int(r.orig_shape[0]), int(r.orig_shape[1])
        # 有效通道数：三通道但 R=G=B 的灰度图按 depth=1 记录，与原始标注保持一致
        depth = 1
        try:
            import cv2
            raw = cv2.imdecode(np.fromfile(src_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is not None:
                if raw.ndim == 2:
                    depth = 1
                elif raw.shape[2] >= 3 and np.array_equal(raw[:, :, 0], raw[:, :, 1]) and np.array_equal(raw[:, :, 1], raw[:, :, 2]):
                    depth = 1 if raw.shape[2] == 3 else int(raw.shape[2])
                else:
                    depth = int(raw.shape[2])
        except Exception:
            pass

        detections = []
        names = r.names if hasattr(r, "names") else model.names
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            clss = r.boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, ci in zip(xyxy, confs, clss):
                name = names.get(int(ci), str(ci)) if isinstance(names, dict) else names[int(ci)]
                detections.append({
                    "name": str(name),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(conf),
                    "truncated": 0,
                    "difficult": 0,
                })
                cls_counter[str(name)] += 1
        detections.sort(key=lambda d: (-d["confidence"], d["name"]))
        n_boxes += len(detections)

        xml_text = build_voc_xml(
            filename, w, h, depth, detections,
            folder=os.path.basename(os.path.normpath(input_dir)),
            include_conf=args.save_conf)
        save_voc_xml(os.path.join(out_xml, stem + ".xml"), xml_text)

        if not args.no_draw:
            img, _ = imread_unicode(src_path)
            vis = draw_detections(img, detections)
            imwrite_unicode(os.path.join(out_img, filename), vis)

        if (i + 1) % 50 == 0 or (i + 1) == len(images):
            print(f"[{i + 1}/{len(images)}] {filename}: {len(detections)} 个目标")

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"完成: 共处理 {len(images)} 张图片, 检出 {n_boxes} 个目标框, 用时 {elapsed:.1f}s")
    print("类别统计:", ", ".join(f"{k}={v}" for k, v in sorted(cls_counter.items())) or "无")
    print(f"结果图片目录: {out_img}")
    print(f"结果 XML 目录: {out_xml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

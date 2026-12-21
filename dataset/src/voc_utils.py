# -*- coding: utf-8 -*-
"""Pascal VOC 标注读写工具（与 NEU-DET 数据集 train/annotations 格式一致）。"""
import glob
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def indent_xml(elem, level=0):
    """递归缩进，使输出 XML 与原始注释文件一样使用制表符缩进。"""
    pad = "\n" + "\t" * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = pad + "\t"
        for child in elem:
            indent_xml(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = pad
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = pad


def parse_voc(xml_path):
    """解析单个 VOC XML -> {'size': (w, h, d), 'objects': [{'name','bbox':[xmin,ymin,xmax,ymax]}]}"""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0")))
    h = int(float(size.findtext("height", "0")))
    d = int(float(size.findtext("depth", "0") or 0))
    objects = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        box = [
            float(bb.findtext("xmin")),
            float(bb.findtext("ymin")),
            float(bb.findtext("xmax")),
            float(bb.findtext("ymax")),
        ]
        objects.append({"name": obj.findtext("name", "").strip(), "bbox": box})
    return {"size": (w, h, d), "objects": objects}


def _clamp_box(box, w, h):
    xmin, ymin, xmax, ymax = box
    xmin = min(max(float(xmin), 0.0), float(w))
    ymin = min(max(float(ymin), 0.0), float(h))
    xmax = min(max(float(xmax), 0.0), float(w))
    ymax = min(max(float(ymax), 0.0), float(h))
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    return xmin, ymin, xmax, ymax


def build_voc_xml(filename, width, height, depth, detections, folder="images", include_conf=False):
    """构造 VOC XML 字符串。

    detections: [{'name': 类别名, 'bbox': [xmin, ymin, xmax, ymax]（像素坐标）,
                  'confidence': 置信度（可选）, 'truncated': 0/1（可选）, 'difficult': 0/1（可选）}]
    输出结构与 train/annotations 下的 xml 保持一致；
    include_conf=True 时额外写入 <confidence> 节点（仅用于评测排序，默认关闭）。
    """
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = folder
    ET.SubElement(ann, "filename").text = filename
    source = ET.SubElement(ann, "source")
    ET.SubElement(source, "database").text = "NEU-DET"
    size = ET.SubElement(ann, "size")
    ET.SubElement(size, "width").text = str(int(width))
    ET.SubElement(size, "height").text = str(int(height))
    ET.SubElement(size, "depth").text = str(int(depth))
    ET.SubElement(ann, "segmented").text = "0"
    for det in detections:
        xmin, ymin, xmax, ymax = _clamp_box(det["bbox"], width, height)
        # VOC 坐标取整，保证 xmax > xmin、ymax > ymin
        xmin_i = int(round(xmin))
        ymin_i = int(round(ymin))
        xmax_i = int(round(xmax))
        ymax_i = int(round(ymax))
        if xmax_i <= xmin_i:
            xmax_i = min(int(width), xmin_i + 1)
        if ymax_i <= ymin_i:
            ymax_i = min(int(height), ymin_i + 1)
        if xmin_i >= width:
            xmin_i = max(0, width - 1)
            xmax_i = int(width)
        if ymin_i >= height:
            ymin_i = max(0, height - 1)
            ymax_i = int(height)
        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = det["name"]
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = str(int(det.get("truncated", 0)))
        ET.SubElement(obj, "difficult").text = str(int(det.get("difficult", 0)))
        if include_conf and det.get("confidence") is not None:
            ET.SubElement(obj, "confidence").text = f"{float(det['confidence']):.6f}"
        bb = ET.SubElement(obj, "bndbox")
        ET.SubElement(bb, "xmin").text = str(xmin_i)
        ET.SubElement(bb, "ymin").text = str(ymin_i)
        ET.SubElement(bb, "xmax").text = str(xmax_i)
        ET.SubElement(bb, "ymax").text = str(ymax_i)
    indent_xml(ann)
    text = ET.tostring(ann, encoding="unicode")
    # minidom 重新排版只用于保证声明/缩进规范；直接写解析器友好的文本
    return text


def save_voc_xml(path, xml_text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml_text)
        f.write("\n")

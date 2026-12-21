# 表面缺陷检测（NEU-DET）— YOLO11s 目标检测
 

## 1. 交付包目录结构

```
dataset/
├── test.py                  # 【提交核心】推理脚本：输入图片文件夹 → 结果图片 + VOC XML
├── run_test.bat             # Windows 命令行封装（等价于 python test.py ...）
├── requirements.txt         # 推理/训练依赖
├── src/
│   ├── __init__.py
│   └── voc_utils.py         # VOC XML 解析/生成工具
├── scripts/
│   ├── prepare_dataset.py   # VOC → YOLO 格式转换，生成 data.yaml
│   ├── evaluate_voc.py      # 基于输出 XML 的端到端 mAP / P / R / F1 评测
│   ├── validate_model.py    # 用 Ultralytics 官方验证流程评估权重并导出 JSON
│   ├── make_preview.py      # 多张结果图拼成预览图
│   └── plot_training_curves.py # 由 results.csv 绘制训练曲线
├── weights/
│   └── best.pt              # 训练得到的最优权重（第 158 轮，约 90.5 MB）
├── input/test               # 测试集输入
├── output/val/
│   ├── images/              # 结果图片（默认参数 conf=0.40）
│   └── xml/                 # 检测结果 XML（默认参数，不含 confidence 节点）
├── train and val/
│   ├── annotations          
│   ├── images               
└── README.md
```

## 2. 环境依赖

本机实测环境：Windows 11、Python 3.14（Anaconda）、NVIDIA GeForce RTX 5070 Ti Laptop 12 GB（CUDA 12.8）、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、ultralytics 8.4.250、opencv-python 5.1.0.95、NumPy 2.4.6、Pillow 13.0.0、Matplotlib 3.11.0。

```bash
# 建议在独立虚拟环境中执行；仅运行 test.py 可只装推理依赖（ultralytics、torch、opencv-python、numpy、Pillow）
pip install -r requirements.txt
```

- 有 NVIDIA 显卡时 `--device 0`（默认自动选择 GPU）；无显卡时 `python test.py ... --device cpu` 也可运行，速度较慢。
- `test.py` 会在导入 torch/ultralytics 前自动设置 `KMP_DUPLICATE_LIB_OK=TRUE`，规避 Windows + Anaconda 下 MKL 与 PyTorch 的 OpenMP 冲突（若系统未安装冲突的 MKL，此设置无副作用）。
- 路径支持中文和空格；结果图写入使用 `cv2.imencode + numpy.tofile`，避免 Windows 下 `cv2.imwrite` 对中文路径失败。

## 3. 测试脚本用法（提交接口）

```bash
python test.py --input  <测试图片文件夹> \
               --output-img <结果图片输出文件夹> \
               --output-xml <检测框 XML 输出文件夹>
```

Windows 下也可以：

```bat
run_test.bat --input "D:\data\test\images" --output-img "D:\data\result\images" --output-xml "D:\data\result\xml"
```

如果只给 `--output-dir <根目录>`（或什么都不给），会自动在该目录下生成 `images/` 与 `xml/`，默认根目录为 `<项目>/output/result`。

**参数说明**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input, -i` | 必填 | 输入图片文件夹，递归查找 `.jpg/.jpeg/.png/.bmp/.tif/.tiff/.webp` |
| `--output-img` | `<项目>/output/result/images` | 结果图片输出目录，文件名与原图相同（带检测框、类别和置信度） |
| `--output-xml` | `<项目>/output/result/xml` | 每个输入图片输出同名 `.xml` |
| `--output-dir` | — | 未单独指定上面两个参数时的输出根目录，自动创建 `images/`、`xml/` |
| `--weights, -w` | `<项目>/weights/best.pt` | 权重路径 |
| `--conf` | `0.40` | 置信度阈值，低于阈值的框不输出（在 val 上按 F1 扫描选出的平衡点，见第 6 节） |
| `--iou` | `0.5` | NMS IoU 阈值 |
| `--imgsz` | 模型内置 `640` | 推理输入尺寸（letterbox 到 640×640，结果坐标再映射回原图） |
| `--device` | 自动 | `0` 表示第一块 GPU，`cpu` 表示 CPU |
| `--batch` | `4` | 批大小。脚本内部按该大小手动分块（每块单独调用 `model.predict`），整批显存占用恒定；显存紧张可设 `1`，显存充足可调大 |
| `--max-det` | `300` | 每张图最多保留框数 |
| `--save-conf` | 关 | 打开后 XML 的 `<object>` 内额外写入 `<confidence>` 标签（文件名 `confidence` 节点位于 `name` 之后、`bndbox` 之前），便于离线阈值调优与 mAP 评测；**正式提交/默认关闭**，输出与原始标注格式完全一致 |
| `--no-draw` | 关 | 只生成 XML，不画结果图 |

示例（默认参数，正式输出风格；本包 `output/val/` 即由此命令生成）：

```bash
python test.py --input "E:/机器视觉/缺陷检测任务测试/dataset/dataset/val/images" \
               --output-img output/val/images --output-xml output/val/xml --device 0
```

实际输出（RTX 5070 Ti Laptop 12GB）：

```
[360/360] scratches_89.jpg: 3 个目标
============================================================
完成: 共处理 360 张图片, 检出 784 个目标框, 用时 4.8s
类别统计: crazing=82, inclusion=217, patches=196, pitted_surface=74, rolled-in_scale=108, scratches=107
结果图片目录: ...\output\val\images
结果 XML 目录: ...\output\val\xml
```

（首张前的 4 秒左右为 Python/Ultralytics/torch 导入与模型加载时间；360 张的纯推理+画图+写 XML 用时约 4.8 秒。）

**输出 XML 与原始标注格式一致**（与原始 `annotations/scratches_124.xml` 对比）：

```xml
<annotation>
	<folder>images</folder>
	<filename>scratches_124.jpg</filename>
	<source>
		<database>NEU-DET</database>
	</source>
	<size>
		<width>200</width>
		<height>200</height>
		<depth>1</depth>
	</size>
	<segmented>0</segmented>
	<object>
		<name>scratches</name>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>44</xmin>
			<ymin>1</ymin>
			<xmax>70</xmax>
			<ymax>139</ymax>
		</bndbox>
	</object>
</annotation>
```

- `folder/filename/source/database/size/segmented/object{name,pose,truncated,difficult,bndbox}` 字段顺序、Tab 缩进、大小写与数据集原标注一致；`depth` 对三通道但 R=G=B 的灰度外观图按 `1` 输出（与原始标注一致）；坐标按原图像素四舍五入取整并裁剪到 `[0, w-1] × [0, h-1]` 范围内；没有检测到目标时仍输出含 `size` 的空标注文件（`<annotation>` 内只有 `folder/filename/source/size/segmented`）。
- 置信度阈值由 `--conf` 控制，阈值以下不输出；NMS 后每张图最多 `--max-det` 个框；同一目标被 NMS 抑制后不会重复输出；检测框按置信度从高到低写入。
- 结果图片保持原图分辨率，框与类别颜色按类别固定：crazing 红、inclusion 橙、patches 黄、pitted_surface 绿、rolled-in_scale 蓝、scratches 品红；标签带对应预测置信度。
- **显存说明**：当前版本 Ultralytics 对“图片路径列表”作为 `source` 时，会把整个列表一次性送入网络做 warmup（`im.shape=(len(source),3,640,640)`），图片一多就会 `CUDA out of memory`，且传入的 `batch` 参数不生效。`test.py` 因此实现了 `_predict_chunks()` 按 `--batch` 手动分块，每块最多 4 张（默认），整批显存恒定（本机约 4–5 GB），360 张全量验证不再 OOM。

## 4. 数据准备

原始数据 `E:\机器视觉\缺陷检测任务测试\dataset\dataset` 为 Pascal VOC 格式（`images/*.jpg` + `annotations/*.xml`），已划分：

| 划分 | 图片数 | 标注框数 | 说明 |
|---|---|---|---|
| train | 1080 | 2504 | 每图 1–9 个框，均值 2.32 |
| val | 360 | 847 | 每图 1–9 个框，均值 2.35 |
| test | — | — | 老师保留，本地没有 |

各类框数（train / val）：crazing 423/126、inclusion 574/218、patches 545/187、pitted_surface 255/101、rolled-in_scale 380/116、scratches 327/99。图片 200×200 灰度外观图，目标框宽高均值约 72×94 像素。

VOC → YOLO（归一化 `class cx cy w h`）转换并生成 `data.yaml`：

```bash
python scripts/prepare_dataset.py \
  --dataset "E:/机器视觉/缺陷检测任务测试/dataset/dataset" \
  --out datasets/neu_det
```

`train.py` 会在训练前自动重复执行该转换（幂等）。

## 5. 训练

```bash
python train.py --model weights/yolo11s.pt --data datasets/neu_det/data.yaml \
  --epochs 200 --imgsz 640 --batch 32 --workers 0 --patience 60 \
  --optimizer AdamW --lr0 0.001 --seed 0 --amp --cache \
  --name neu_det_yolo11s
```

> `weights/yolo11s.pt`（COCO 预训练初始权重，约 18.4 MB）需从 Ultralytics 官方发布获取后放到 `weights/` 下；提交包只带训练好的 `weights/best.pt`，重新训练时才需要它。

实际训练配置（来自 `runs/neu_det_yolo11s/args.yaml` 与最终检查点内 `train_args`）：

- 模型 YOLO11s（约 9.4 M 参数），`imgsz=640`，`batch=32`，`epochs=200`，`patience=60`，`workers=0`，`cache=True`，`amp=True`，`seed=0`，`deterministic=True`；优化器 **AdamW**，`lr0=0.001`，`lrf=0.01`，余弦退火 `cos_lr=True`，warmup 3 个 epoch。
- 数据增强：Ultralytics 默认 HSV 色调/饱和度/亮度、水平翻转 `fliplr=0.5`、随机缩放 `scale=0.5`、平移 `translate=0.1`、Mosaic `mosaic=1.0`（最后 10 轮关闭 `close_mosaic=10`）；显式设置 `mixup=0.0`、`degrees=0.0`（钢材缺陷的划痕/条纹有方向性，不做旋转/混合）。
- 每轮结束在 val 上验证，按当前版本 Ultralytics 的默认 fitness（本版本即 `mAP50-95`）保存 `runs/neu_det_yolo11s/weights/best.pt`。实际共写入 **186 轮**记录（含断点续训），**第 158 轮**为最优（mAP50-95 = 0.4338），第 159–186 轮未超过它；按用户要求于第 186 轮结束后停止训练，未继续跑满 200 轮。报告指标使用的权重即第 158 轮的 `best.pt`。
- Windows 上 DataLoader 多进程（`workers>0`）每个子进程都会加载一份 CUDA 运行库，在页面文件受限的机器上会报 `bad allocation / WinError 1455`，因此本项目固定 `workers=0`；并设置 `KMP_DUPLICATE_LIB_OK=TRUE` 规避 Anaconda 下 MKL 与 PyTorch 的 OpenMP 冲突。训练仍可稳定占满 GPU（约 10–15 s/epoch，本机全量 186 轮约 35 分钟）。
- 断点续训：`python train.py --name neu_det_yolo11s --resume`（缺省读取 `runs/neu_det_yolo11s/weights/last.pt`，超参沿用检查点）。

训练产物位于 `runs/neu_det_yolo11s/`：`results.csv`（每轮损失与指标）、`args.yaml`、`weights/best.pt`、`weights/last.pt`、`labels.jpg`、`train_batch*.jpg` 等；提交权重为复制到 `weights/best.pt` 的最优检查点（SHA256 `191CF72B1A40382E105288627845E5B5072E9930FB39B91458FF392F5DC3FF56`）。

## 6. 评估结果

> 以下均在 **val 验证集（360 图、847 个标注框）** 上计算，未使用也不存在任何 test 标注。两种评估流程协议不同，数值不可直接互换比较，请以对应协议为准。

### 6.1 Ultralytics 官方 val 流程（主指标）

命令：`python scripts/validate_model.py --weights weights/best.pt --device 0`（`imgsz=640`、`batch=16`、`conf=0.001`、`iou=0.6`、plots=True），结果保存于 `docs/ultralytics_val_metrics.json`，曲线见 `docs/val_curves/`。

| 类别 | 实例数 | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| all | 847 | 0.7356 | 0.7520 | **0.7673** | **0.4304** |
| crazing | 126 | 0.5364 | 0.4776 | 0.4677 | 0.1492 |
| inclusion | 218 | 0.7765 | 0.8290 | 0.8429 | 0.4743 |
| patches | 187 | 0.8511 | 0.9251 | 0.9381 | 0.6160 |
| pitted_surface | 101 | 0.8163 | 0.7030 | 0.7893 | 0.4901 |
| rolled-in_scale | 116 | 0.5693 | 0.6381 | 0.6135 | 0.2540 |
| scratches | 99 | 0.8641 | 0.9394 | 0.9520 | 0.5990 |

Ultralytics 报告的推理速度（RTX 5070 Ti Laptop 12GB，batch=16）：预处理 0.28 ms + 推理 3.24 ms + 后处理 0.79 ms / 张。

### 6.2 独立端到端 XML 评测（`test.py` 输出 → `scripts/evaluate_voc.py`）

该流程把 `test.py` **实际写出的 XML** 与原始 val 标注比对，VOC 全点插值 AP（IoU 0.5:0.05:0.95 十阈值平均），同类预测按置信度从高到低贪心匹配，IoU 阈值 0.5 下统计 P/R/F1。为完整评估 mAP，用 `--conf 0.001 --save-conf` 生成 `output/val_eval/`（360 图、8993 个候选框），只用于评测。

- mAP（`docs/metrics_val_conf001.json`）：**mAP@0.5 = 0.7313，mAP@0.5:0.95 = 0.3856**。

| 类别 | AP@0.5 | AP@0.5:0.95 | P@conf0.40 | R@conf0.40 | F1@conf0.40 |
|---|---:|---:|---:|---:|---:|
| crazing | 0.3591 | 0.1088 | 0.4878 | 0.3175 | 0.3846 |
| inclusion | 0.8206 | 0.4405 | 0.7742 | 0.7706 | 0.7724 |
| patches | 0.9141 | 0.5743 | 0.8571 | 0.8984 | 0.8773 |
| pitted_surface | 0.7530 | 0.4072 | 0.8243 | 0.6040 | 0.6971 |
| rolled-in_scale | 0.5945 | 0.2308 | 0.6481 | 0.6034 | 0.6250 |
| scratches | 0.9467 | 0.5517 | 0.8318 | 0.8990 | 0.8641 |

- 默认 `--conf 0.40`（`docs/metrics_val_conf040.json`）：整体 **P = 0.7602，R = 0.7037，F1 = 0.7308**（TP=596，FP=188，FN=251；共输出 784 框，GT 847 框）。
- 与 Ultralytics 数值差异的原因：Ultralytics 内部使用不同的匹配实现、NMS/conf/iou 设置与半精度推理；本脚本评测的是落盘后的整数坐标 XML（坐标四舍五入到像素），更接近“老师拿到 XML 后评分”的真实链路。

### 6.3 置信度阈值选择（val 上扫描，`docs/threshold_sweep.csv`）

| conf | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.6806 | 0.7473 | 0.7124 | 633 | 297 | 214 |
| 0.35 | 0.7348 | 0.7131 | 0.7238 | 604 | 218 | 243 |
| **0.40（默认）** | **0.7602** | **0.7037** | **0.7308** | 596 | 188 | 251 |
| 0.45 | 0.7900 | 0.6883 | 0.7356（峰值） | 583 | 155 | 264 |
| 0.50 | 0.8188 | 0.6671 | 0.7352 | 565 | 125 | 282 |
| 0.55 | 0.8478 | 0.6446 | 0.7324 | 546 | 98 | 301 |

默认取 0.40：F1 与峰值（0.45 的 0.7356）仅差约 0.005，但召回高约 1.5 个百分点；`--conf` 可按应用场景调整（漏检代价高用 0.25–0.35，误报代价高用 0.45–0.55）。mAP 由全部预测的排序决定，在本数据上对阈值过滤不敏感（0.001–0.60 均约 0.7313 / 0.3856）。

### 6.4 效果预览

![val 6 类检测效果](docs/preview_val_6.jpg)

![训练曲线](docs/training_curves.png)

## 7. 复现步骤

```bash
# 1) 环境（Python 3.10+，建议与第 2 节版本一致）
pip install -r requirements.txt
# 2) 数据转换（生成 datasets/neu_det）
python scripts/prepare_dataset.py --dataset "E:/机器视觉/缺陷检测任务测试/dataset/dataset" --out datasets/neu_det
# 3) 训练（GPU，186 轮约 35–40 分钟；本机实际配置）
python train.py --model weights/yolo11s.pt --epochs 200 --batch 32 --workers 0 --patience 60 \
  --optimizer AdamW --lr0 0.001 --seed 0 --amp --cache --name neu_det_yolo11s
# 4) 复制最优权重
cp runs/neu_det_yolo11s/weights/best.pt weights/best.pt
# 5) 默认推理（生成干净 XML + 结果图）
python test.py --input ".../dataset/val/images" --output-img output/val/images --output-xml output/val/xml --device 0
# 6) 官方 val 指标
python scripts/validate_model.py --weights weights/best.pt --device 0
# 7) 端到端 XML 评测（低阈值保存置信度用于 mAP；再用不同 conf 统计 P/R/F1）
python test.py --input ".../dataset/val/images" --output-img output/val_eval/images --output-xml output/val_eval/xml --conf 0.001 --save-conf --device 0
python scripts/evaluate_voc.py --gt ".../dataset/val/annotations" --pred output/val_eval/xml --conf 0.001 --out docs/metrics_val_conf001.json
python scripts/evaluate_voc.py --gt ".../dataset/val/annotations" --pred output/val_eval/xml --conf 0.40  --out docs/metrics_val_conf040.json
# 8) 可选：重新生成预览与曲线
python scripts/make_preview.py --images output/val/images --out docs/preview_val_6.jpg --cols 3 --scale 2
python scripts/plot_training_curves.py
```

`run_test.bat` 等价于 `python test.py %*`；快速自检可直接运行：

```bat
python test.py --input sample_input --output-img output/smoke/images --output-xml output/smoke/xml --device 0
```

## 8. 局限与说明

- 模型在 200×200 图上训练，测试时 Ultralytics 自动放大到 640×640（letterbox），结果坐标按比例还原并裁剪到原图像素范围。
- 类别不均衡明显：`patches`、`scratches` 表现最好（AP50 均 > 0.91）；`crazing`（细密网状裂纹、目标大、界限模糊）最难（AP50 0.36–0.47、AP50-95 仅 0.15 左右），在默认高阈值下召回偏低（0.3175），可通过降低 `--conf` 或针对该类做数据增强/重采样改善；`rolled-in_scale` 居中（AP50 0.59–0.61）。这与公开 NEU-DET 基准的难点一致。
- 若在无 NVIDIA GPU 的机器上运行，请加 `--device cpu`；若显存不足，降低 `--batch`（最小 1）或确认没有其他进程占用显存。

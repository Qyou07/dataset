# -*- coding: utf-8 -*-
"""把若干张结果图片拼成一张放大的预览图，方便查看检测效果。

用法:
    python scripts/make_preview.py --images output/val/images --names crazing_1.jpg ... \
        --out docs/preview.jpg --cols 3 --scale 2
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--title", default="")
    ap.add_argument("--titles", nargs="*", default=None, help="每张图下方的说明文字")
    args = ap.parse_args()

    tiles = []
    for n in args.names:
        p = n if os.path.isabs(n) else os.path.join(args.images, n)
        im = Image.open(p).convert("RGB")
        w, h = im.size
        tiles.append(im.resize((w * args.scale, h * args.scale), Image.LANCZOS))
    tw, th = tiles[0].size
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    pad = 14
    cap_h = 30 if args.titles else 0
    title_h = 44 if args.title else 0
    W = pad + cols * (tw + pad)
    H = title_h + pad + rows * (th + cap_h + pad)
    canvas = Image.new("RGB", (W, H), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    font_title = load_font(22)
    font_cap = load_font(15)
    if args.title:
        draw.text((pad, 10), args.title, fill=(20, 30, 45), font=font_title)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = title_h + pad + r * (th + cap_h + pad)
        canvas.paste(tile, (x, y))
        draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(190, 196, 204), width=1)
        if args.titles:
            t = args.titles[i] if i < len(args.titles) else ""
            draw.text((x + 2, y + th + 5), t, fill=(40, 50, 65), font=font_cap)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    canvas.save(args.out, quality=92)
    print("saved ->", args.out, canvas.size)


if __name__ == "__main__":
    main()

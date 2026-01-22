from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/processed_96_gray")
    ap.add_argument("--size", type=int, default=96)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = [p for p in in_dir.iterdir() if p.is_dir()]
    if not class_dirs:
        raise SystemExit(f"No class folders in {in_dir}")

    for cls in class_dirs:
        dst = out_dir / cls.name
        dst.mkdir(parents=True, exist_ok=True)

        for src in cls.glob("*.*"):
            try:
                img = Image.open(src).convert("L")  # grayscale
                img = center_crop_square(img)
                img = img.resize((args.size, args.size), Image.BILINEAR)
                (dst / (src.stem + ".png")).write_bytes(_to_png_bytes(img))
            except Exception as e:
                print(f"Skip {src}: {e}")

    print(f"Done: {out_dir}")
    return 0


def _to_png_bytes(img: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


if __name__ == "__main__":
    raise SystemExit(main())

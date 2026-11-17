"""Przywróć 5 PNG z zip backup + skróć tylko prawy tytuł (suptitle meczu bez zmian)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ZIP_DIR = ROOT / "export" / "_zip_restore"
TOP5 = ("example_01.png", "example_03.png", "example_08.png", "example_18.png", "example_21.png")
OUT_DIRS = (
    ROOT / "export" / "hybrid_top5_jepa",
    ROOT / "export" / "hybrid_vs_drefsante",
)
RIGHT = "Ten sam moment: alternatywny plan szablonu MB"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arialbd.ttf", "Arial Bold.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def patch_right_title(path: Path) -> None:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    x0 = int(w * 0.50)
    y0 = int(h * 0.128)
    y1 = int(h * 0.178)
    draw.rectangle([x0, y0, w, y1], fill="white")
    fb = max(22, int(w / 220))
    font = _font(fb)
    tw = draw.textlength(RIGHT, font=font)
    tx = x0 + max(4, (w - x0 - tw) / 2)
    ty = int(h * 0.138)
    draw.text((tx, ty), RIGHT, fill="black", font=font)
    im.save(path, dpi=(300, 300))


def main() -> int:
    if not ZIP_DIR.is_dir():
        print("Brak export/_zip_restore — rozpakuj hybrid_vs_drefsante.zip", file=sys.stderr)
        return 1
    for name in TOP5:
        src = ZIP_DIR / name
        if not src.is_file():
            print(f"Brak {src}", file=sys.stderr)
            return 1
        for d in OUT_DIRS:
            d.mkdir(parents=True, exist_ok=True)
            dst = d / name
            shutil.copy2(src, dst)
            patch_right_title(dst)
            print("OK", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

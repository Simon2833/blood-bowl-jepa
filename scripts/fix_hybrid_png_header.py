"""Napraw zepsuty nagłówek (overlap po repaint) — tylko tekst z index.json, boisko bez zmian."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TOP5 = ("example_01.png", "example_03.png", "example_08.png", "example_18.png", "example_21.png")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ("arialbd.ttf", "Arial Bold.ttf") if bold else ("arial.ttf", "Arial.ttf", "segoeui.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _header_line(ex: dict) -> str:
    opp = ex.get("opponent", "drefsante")
    jg = float(ex.get("j_gen", 0))
    jt = float(ex.get("j_tpl", 0))
    return (
        f"Mecz {ex.get('game_idx', '?')} vs {opp} | wynik {ex.get('score', '?')} | "
        f"J generated={jg:.4f}  szablon MB={jt:.4f}  dJ={jg - jt:+.4f} | "
        f"wykonano={'tak' if ex.get('executed') else 'nie'} | "
        f"stoi na boisku: {ex.get('own_on_pitch', '?')} vs {ex.get('opp_on_pitch', '?')} "
        f"(szary={opp})"
    )


def fix_png(path: Path, ex: dict) -> None:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    # Usuń cały stary nagłówek matplotlib + artefakty repaint (boisko zostaje niżej)
    y_clear = int(h * 0.205)
    draw.rectangle([0, 0, w, y_clear], fill="white")

    fs = max(32, int(w / 155))
    fb = max(28, int(w / 185))
    f_s = _font(fs)
    f_b = _font(fb, bold=True)

    sup = _header_line(ex)
    tw = draw.textlength(sup, font=f_s)
    draw.text(((w - tw) / 2, int(h * 0.022)), sup, fill="black", font=f_s)

    opp = ex.get("opponent", "drefsante")
    left = f"Hybrid: wybor generated (JEPA) | mecz vs {opp}"
    right = "Ten sam moment: alternatywny plan szablonu MB"
    y_t = int(h * 0.118)
    lw = draw.textlength(left, font=f_b)
    draw.text(((w / 2 - lw) / 2, y_t), left, fill="black", font=f_b)
    rw = draw.textlength(right, font=f_b)
    draw.text((w / 2 + (w / 2 - rw) / 2, y_t), right, fill="black", font=f_b)

    im.save(path, dpi=(300, 300))


def main() -> int:
    index_path = ROOT / "export" / "hybrid_vs_drefsante" / "index.json"
    if not index_path.is_file():
        print("Brak index.json", file=sys.stderr)
        return 1
    data = json.loads(index_path.read_text(encoding="utf-8"))
    by_png = {e["png"]: e for e in data["examples"]}

    dirs = [ROOT / "export" / "hybrid_top5_jepa", ROOT / "export" / "hybrid_vs_drefsante"]
    for name in TOP5:
        ex = by_png.get(name)
        if not ex:
            print(f"Brak metadanych dla {name}", file=sys.stderr)
            return 1
        for d in dirs:
            p = d / name
            if p.is_file():
                fix_png(p, ex)
                print("Naprawiono", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

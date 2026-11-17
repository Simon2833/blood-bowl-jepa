"""Lokalna galeria PNG formacji — otwórz w przeglądarce.

  .venv\\Scripts\\python.exe scripts/serve_viz_gallery.py

Potem: http://127.0.0.1:8765/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "runs" / "viz"


def _build_gallery_html() -> str:
    sections: list[tuple[str, list[Path]]] = []
    order = (
        "hybrid_dref_good",
        "hybrid_dref_bad_topk",
        "hybrid_dref_questionable",
        "hybrid_generated_examples",
    )
    for name in order:
        d = VIZ / name
        if not d.is_dir():
            continue
        pngs = sorted(d.glob("example_*.png"))
        if pngs:
            sections.append((name, pngs))
    for d in sorted(VIZ.iterdir()):
        if not d.is_dir() or d.name in order:
            continue
        pngs = sorted(d.glob("example_*.png"))
        if pngs:
            sections.append((d.name, pngs))

    parts = [
        "<!DOCTYPE html><html lang='pl'><head><meta charset='utf-8'>",
        "<title>Hybrid formation viz</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;margin:1rem 2rem;background:#f5f5f5;}",
        "h1{font-size:1.4rem;} h2{margin-top:2rem;border-bottom:1px solid #ccc;}",
        "figure{margin:1.5rem 0;background:#fff;padding:1rem;border-radius:8px;",
        "box-shadow:0 1px 4px rgba(0,0,0,.08);}",
        "img{max-width:100%;height:auto;border:1px solid #ddd;}",
        "figcaption{font-size:.9rem;color:#444;margin-top:.5rem;}",
        "a{color:#1155cc;}",
        ".meta{font-size:.85rem;color:#666;}",
        "</style></head><body>",
        "<h1>Wizualizacje formacji hybrid</h1>",
        "<p class='meta'>Serwer lokalny z <code>runs/viz/</code>. "
        "Legenda na PNG: gruba zielona = wykonany ruch, przerywana = plan.</p>",
        "<p><a href='README.md'>README.md</a> (katalog tekstowy)</p>",
    ]
    for folder, pngs in sections:
        parts.append(f"<h2>{folder}/</h2>")
        idx_path = VIZ / folder / "index.json"
        notes: dict[str, str] = {}
        if idx_path.is_file():
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
                for ex in data.get("examples", []):
                    w = ex.get("why_notes") or []
                    notes[ex.get("png", "")] = " ".join(w)[:200]
            except json.JSONDecodeError:
                pass
        for p in pngs:
            rel = f"{folder}/{p.name}".replace("\\", "/")
            cap = notes.get(p.name, "")
            parts.append(
                f"<figure id='{folder}-{p.stem}'>"
                f"<a href='{rel}' target='_blank'><img src='{rel}' alt='{rel}' loading='lazy'></a>"
                f"<figcaption><strong>{rel}</strong>"
                + (f"<br>{cap}" if cap else "")
                + "</figcaption></figure>"
            )
    parts.append("</body></html>")
    return "".join(parts)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIZ), **kwargs)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = _build_gallery_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if not VIZ.is_dir():
        print(f"Brak folderu: {VIZ}", file=sys.stderr)
        return 1
    os.chdir(VIZ)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Galeria: {url}")
    print(f"Folder:  {VIZ}")
    print("Ctrl+C aby zatrzymac.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

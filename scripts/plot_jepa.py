"""Wykres loss z treningu JEPA (history.json)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--history",
        type=Path,
        default=None,
        help="Plik history.json (domyślnie najnowszy w runs/jepa/)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="PNG wyjściowy (domyślnie obok history jako loss.png)",
    )
    return p.parse_args()


def resolve_history(path: Path | None) -> Path:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = sorted(
        (ROOT / "runs" / "jepa").glob("*/history.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("Brak runs/jepa/*/history.json")
    return candidates[0]


def main() -> int:
    args = parse_args()
    history_path = resolve_history(args.history)
    rows = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = [r["epoch"] for r in rows]
    train = [r["train_loss"] for r in rows]
    val = [r["val_loss"] for r in rows]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train, label="train", marker="o", markersize=3)
    ax.plot(epochs, val, label="val", marker="o", markersize=3)
    best_idx = min(range(len(val)), key=lambda i: val[i])
    ax.axvline(epochs[best_idx], color="gray", linestyle="--", alpha=0.6, label=f"best ep {epochs[best_idx]}")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("MSE loss (latent)")
    ax.set_title(f"JEPA trening — {history_path.parent.name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = args.out or history_path.parent / "loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Zapisano {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

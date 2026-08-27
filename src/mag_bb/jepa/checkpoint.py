"""Ładowanie checkpointu JEPA."""
from __future__ import annotations

from pathlib import Path

import torch

from mag_bb.jepa.model import JEPAModel

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JEPA_RUN = ROOT / "runs" / "jepa"
BEST_CHECKPOINT_PIN = DEFAULT_JEPA_RUN / "BEST_CHECKPOINT"
SCRIPTED_CHECKPOINT_PIN = DEFAULT_JEPA_RUN / "CHECKPOINT_SCRIPTED"
V2_CHECKPOINT_PIN = DEFAULT_JEPA_RUN / "v2" / "BEST_CHECKPOINT"

_PIN_FILES = {
    "best": BEST_CHECKPOINT_PIN,
    "scripted": SCRIPTED_CHECKPOINT_PIN,
    "v1_baseline": DEFAULT_JEPA_RUN / "v1" / "PIN_BASELINE_JEPA",
    "v1_dref": DEFAULT_JEPA_RUN / "v1" / "PIN_DREF_JEPA",
    "v2": V2_CHECKPOINT_PIN,
}


def resolve_jepa_checkpoint(
    path: Path | str | None = None,
    *,
    pin: str = "best",
) -> Path:
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Brak checkpointu JEPA: {p}")
        return p

    pin_file = _PIN_FILES.get(pin, BEST_CHECKPOINT_PIN)
    if pin_file.is_file():
        raw = pin_file.read_text(encoding="utf-8").strip()
        if raw:
            pinned = Path(raw)
            if not pinned.is_absolute():
                pinned = ROOT / pinned
            if pinned.is_file():
                return pinned

    candidates = sorted(
        DEFAULT_JEPA_RUN.glob("*/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Brak best.pt w {DEFAULT_JEPA_RUN} — uruchom scripts/train_jepa.py"
        )
    return candidates[0]


def load_jepa_checkpoint(
    path: Path | str | None = None,
    *,
    device: str | torch.device = "cpu",
) -> tuple[JEPAModel, dict]:
    ckpt_path = resolve_jepa_checkpoint(path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    latent_dim = int(args.get("latent_dim", 256))

    model = JEPAModel(latent_dim=latent_dim)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, ckpt

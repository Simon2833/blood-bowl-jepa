"""Wersjonowanie checkpointów JEPA: v1 (zamrożone) vs v2 (nowe eksperymenty)."""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JEPA_ROOT = ROOT / "runs" / "jepa"

# v1 — zamrożone modele produkcyjne / eksperyment dref (nie nadpisywać treningiem v2)
V1_DIR = JEPA_ROOT / "v1"
V1_BASELINE_CKPT = V1_DIR / "baseline_jepa" / "best.pt"
V1_DREF_CKPT = V1_DIR / "dref_jepa" / "best.pt"
V1_MANIFEST = V1_DIR / "manifest.json"
PIN_V1_BASELINE = V1_DIR / "PIN_BASELINE_JEPA"
PIN_V1_DREF = V1_DIR / "PIN_DREF_JEPA"

# v2 — kolejne treningi i testy
V2_DIR = JEPA_ROOT / "v2"
PIN_V2 = V2_DIR / "BEST_CHECKPOINT"

# Legacy piny (wskazują na v1 po freeze)
LEGACY_PIN_SCRIPTED = JEPA_ROOT / "CHECKPOINT_SCRIPTED"
LEGACY_PIN_BEST = JEPA_ROOT / "BEST_CHECKPOINT"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _copy_ckpt(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Brak checkpointu: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _read_pin(pin: Path) -> Path | None:
    if not pin.is_file():
        return None
    raw = pin.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p if p.is_file() else None


def freeze_v1(
    *,
    baseline_src: Path | None = None,
    dref_src: Path | None = None,
    force: bool = False,
) -> dict:
    """Skopiuj obecne checkpointy do runs/jepa/v1/ i zaktualizuj piny."""
    if V1_MANIFEST.is_file() and not force:
        return json.loads(V1_MANIFEST.read_text(encoding="utf-8"))

    baseline_src = baseline_src or _read_pin(LEGACY_PIN_SCRIPTED)
    dref_src = dref_src or _read_pin(LEGACY_PIN_BEST)
    if baseline_src is None:
        raise FileNotFoundError(
            "Brak baseline — ustaw runs/jepa/CHECKPOINT_SCRIPTED lub podaj baseline_src"
        )
    if dref_src is None:
        raise FileNotFoundError(
            "Brak dref — ustaw runs/jepa/BEST_CHECKPOINT lub podaj dref_src"
        )

    _copy_ckpt(baseline_src, V1_BASELINE_CKPT)
    _copy_ckpt(dref_src, V1_DREF_CKPT)

    manifest = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "baseline_jepa": {
            "role": "formation-jepa (główny agent, vs scripted)",
            "source": _rel(baseline_src),
            "frozen": _rel(V1_BASELINE_CKPT),
        },
        "dref_jepa": {
            "role": "formation-jepa-dref (eksperyment vs drefsante)",
            "source": _rel(dref_src),
            "frozen": _rel(V1_DREF_CKPT),
        },
    }
    V1_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for pin, target in (
        (PIN_V1_BASELINE, V1_BASELINE_CKPT),
        (PIN_V1_DREF, V1_DREF_CKPT),
        (LEGACY_PIN_SCRIPTED, V1_BASELINE_CKPT),
        (LEGACY_PIN_BEST, V1_DREF_CKPT),
    ):
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(_rel(target) + "\n", encoding="utf-8")

    return manifest


def resolve_version_checkpoint(
    version: str,
    *,
    role: str = "baseline",
) -> Path:
    """version: v1 | v2 | legacy pins (scripted/best)."""
    v = version.lower().strip()
    if v in ("v1", "1"):
        if role in ("dref", "drefsante", "jepa-dref"):
            if V1_DREF_CKPT.is_file():
                return V1_DREF_CKPT
            p = _read_pin(PIN_V1_DREF)
            if p:
                return p
        if V1_BASELINE_CKPT.is_file():
            return V1_BASELINE_CKPT
        p = _read_pin(PIN_V1_BASELINE)
        if p:
            return p
    if v in ("v2", "2"):
        p = _read_pin(PIN_V2)
        if p:
            return p
        candidates = sorted(V2_DIR.glob("*/best.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]
        raise FileNotFoundError(f"Brak checkpointu JEPA v2 w {V2_DIR} — uruchom pipeline_jepav2.py")

    raise ValueError(f"Nieznana wersja JEPA: {version!r}")

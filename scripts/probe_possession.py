"""Sonda trzech klas posiadania. v1 i spatial g72, drugi shard, bez meczu.

Etykieta to nakładanie warstwy piłki na własnego albo cudzego zawodnika.
Odczyt liniowy ma wyjść wyraźnie powyżej klasy większości na drugim shardzie.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import ball_cell, layer_ids  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.spatial import load_spatial  # noqa: E402
from probe_jepa_latent import pre_pool, ridge_predict  # noqa: E402

SPATIAL = ROOT / "runs" / "jepa" / "spatial_selfplay" / "g72" / "train" / "best.pt"
OUT = ROOT / "runs" / "eval" / "probe_possession.json"


def _label(spatial: np.ndarray, ids: dict[str, int]) -> int | None:
    cell = ball_cell(spatial[ids["balls"]])
    if cell is None:
        return None
    y, x = cell
    if float(spatial[ids["own players"], y, x]) > 0.5:
        return 0
    if float(spatial[ids["opp players"], y, x]) > 0.5:
        return 1
    return 2


def _take(path: Path, ids: dict[str, int], rows: int, rng: random.Random):
    shard = torch.load(path, weights_only=False)
    spatial = shard["spatial_t"]
    non_spatial = shard["non_spatial_t"]
    total = int(spatial.shape[0])
    pick = rng.sample(range(total), min(rows, total))
    xs = []
    ns = []
    ys = []
    for row in pick:
        plane = spatial[row]
        if torch.is_tensor(plane):
            plane = plane.float().numpy()
        label = _label(plane, ids)
        if label is None:
            continue
        side = non_spatial[row]
        if torch.is_tensor(side):
            side = side.float()
        else:
            side = torch.tensor(side, dtype=torch.float32)
        xs.append(torch.from_numpy(np.ascontiguousarray(plane, dtype=np.float32)))
        ns.append(side.float())
        ys.append(label)
    del shard
    if not xs:
        return None
    return torch.stack(xs), torch.stack(ns), torch.tensor(ys, dtype=torch.float32)


def _accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return round(float((pred == y).float().mean()), 4)


def _majority(y: torch.Tensor) -> float:
    counts = torch.bincount(y.long(), minlength=3).float()
    return round(float(counts.max() / counts.sum().clamp_min(1)), 4)


def _readout(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor) -> dict:
    scores = []
    for cls in range(3):
        target = (y_train == cls).float()
        pred = ridge_predict(x_train, target, x_test, lam=1.0)
        scores.append(pred)
    stacked = torch.stack(scores, dim=1)
    chosen = stacked.argmax(dim=1).float()
    acc = _accuracy(chosen, y_test)
    majority = _majority(y_test)
    return {
        "acc": acc,
        "majority": majority,
        "above_majority": bool(acc >= majority + 0.15),
        "n_test": int(y_test.shape[0]),
    }


def _classes(y: torch.Tensor) -> dict:
    counts = torch.bincount(y.long(), minlength=3).tolist()
    return {"us": int(counts[0]), "them": int(counts[1]), "loose": int(counts[2])}


def main() -> int:
    ids = layer_ids()
    data = ROOT / "data" / "jepa" / "transitions"
    files = sorted(p for p in data.glob("*.pt") if "random" not in p.name)
    rng = random.Random(1)
    train_path, test_path = rng.sample(files, 2)
    train = _take(train_path, ids, 700, rng)
    test = _take(test_path, ids, 700, random.Random(2))
    if train is None or test is None:
        raise RuntimeError("Shard bez piłki")
    x_tr, n_tr, y_tr = train
    x_te, n_te, y_te = test
    device = torch.device("cpu")

    model, _ = load_jepa_checkpoint(resolve_jepa_checkpoint(pin="scripted"), device=device)
    model.eval()
    encoder = model.target_encoder
    with torch.no_grad():
        pool_tr = encoder(x_tr, n_tr)
        pool_te = encoder(x_te, n_te)
        map_tr = pre_pool(encoder, x_tr).flatten(1)
        map_te = pre_pool(encoder, x_te).flatten(1)

    spatial_model, _ = load_spatial(SPATIAL, device=device)
    spatial_model.eval()

    def spatial_map(spatial, non_spatial):
        chunks = []
        for start in range(0, spatial.shape[0], 64):
            full, _local = spatial_model.encode_context(
                spatial[start : start + 64], non_spatial[start : start + 64]
            )
            chunks.append(full.flatten(1))
        return torch.cat(chunks, dim=0)

    with torch.no_grad():
        spat_tr = spatial_map(x_tr, n_tr)
        spat_te = spatial_map(x_te, n_te)

    overlap = {
        "acc": 1.0,
        "note": "etykieta jest tym nakładaniem, więc trafia zawsze",
        "train": _classes(y_tr),
        "test": _classes(y_te),
    }
    pooled = _readout(pool_tr, y_tr, pool_te, y_te)
    prepool = _readout(map_tr, y_tr, map_te, y_te)
    spatial = _readout(spat_tr, y_tr, spat_te, y_te)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shard": train_path.name,
        "test_shard": test_path.name,
        "classes": "0 nasz nosiciel, 1 ich nosiciel, 2 luzem",
        "overlap": overlap,
        "v1_pooled_256": pooled,
        "v1_pre_pool": prepool,
        "spatial_g72_map": spatial,
        "gap_is_model": bool(prepool["above_majority"] or spatial["above_majority"])
        and not pooled["above_majority"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

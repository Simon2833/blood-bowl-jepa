"""Przy kryciu: czy predykcja v1 jest bliżej stania niż przesunięcia piłki."""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import ball_cell, layer_ids  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402


def shift_ball(spatial: np.ndarray, ball_i: int, dx: int) -> np.ndarray:
    out = spatial.copy()
    plane = out[ball_i]
    ys, xs = np.where(plane > 0.5)
    out[ball_i] = 0.0
    width = plane.shape[1]
    for y, x in zip(ys, xs):
        out[ball_i, int(y), int(np.clip(int(x) + dx, 0, width - 1))] = 1.0
    return out


def align(pred: torch.Tensor, z: torch.Tensor) -> float:
    mse = F.mse_loss(pred, z).item()
    cos = F.cosine_similarity(pred, z, dim=-1).item()
    return -mse + 0.5 * cos


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--marked", type=int, default=120)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "jepa" / "transitions")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval" / "audit_predictor_stay.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ids = layer_ids()
    ball_i, own_i, tz_i = ids["balls"], ids["own players"], ids["opp tackle zones"]
    device = torch.device("cpu")
    model, _ = load_jepa_checkpoint(resolve_jepa_checkpoint(pin="scripted"), device=device)
    model.eval()
    rng = random.Random(args.seed)
    files = sorted(args.data.glob("*.pt"))
    picked = rng.sample(files, min(3, len(files)))
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for path in picked:
        if len(samples) >= args.marked:
            break
        shard = torch.load(path, weights_only=False)
        rows = list(range(int(shard["spatial_t"].shape[0])))
        rng.shuffle(rows)
        for row in rows:
            spatial = shard["spatial_t"][row].float().numpy()
            future = shard["spatial_tk"][row].float().numpy()
            cell = ball_cell(spatial[ball_i])
            cell_k = ball_cell(future[ball_i])
            if cell is None or cell_k is None or cell[1] != cell_k[1]:
                continue
            y, x = cell
            if float(spatial[own_i, y, x]) <= 0.5 or float(spatial[tz_i, y, x]) <= 0.0:
                continue
            samples.append((spatial, future, shard["non_spatial_t"][row].float().numpy()))
            if len(samples) >= args.marked:
                break
        del shard

    prefer_stay = 0
    gaps: list[float] = []
    with torch.no_grad():
        for spatial, future, non_spatial in samples:
            sp = torch.from_numpy(spatial).unsqueeze(0)
            nsp = torch.from_numpy(non_spatial).unsqueeze(0)
            pred = model.predict(model.encode_context(sp, nsp))
            z_stay = model.encode_target(torch.from_numpy(future).unsqueeze(0), nsp)
            stay = align(pred, z_stay)
            moved = []
            for dx in (4, -4):
                shifted = shift_ball(future, ball_i, dx)
                z_move = model.encode_target(torch.from_numpy(shifted).unsqueeze(0), nsp)
                moved.append(align(pred, z_move))
            best_move = max(moved)
            gaps.append(stay - best_move)
            if stay >= best_move:
                prefer_stay += 1
    n = len(samples)
    rate = round(prefer_stay / n, 4) if n else None
    gap = round(sum(gaps) / n, 5) if n else None
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_marked_stay": n,
        "prefer_real_future": prefer_stay,
        "prefer_real_future_rate": rate,
        "mean_gap_stay_minus_shift": gap,
        "conclusion": (
            "przy kryciu predykcja jest bliżej prawdziwej przyszłości, w której piłka stoi, niż przesunięcia piłki — głowa nie używa score_delta"
            if rate is not None and rate >= 0.8
            else "przesunięcie piłki nie jest systematycznie gorsze od prawdziwej przyszłości"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Sonda: kolumna piłki z wektora 256 i z mapy cech przed AdaptiveAvgPool."""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import ball_cell, layer_ids  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402


def ridge_predict(x_train: torch.Tensor, y_train: torch.Tensor, x_test: torch.Tensor, lam: float) -> torch.Tensor:
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp_min(1e-6)
    xt = (x_train - mean) / std
    xe = (x_test - mean) / std
    y_mean = y_train.mean()
    y_c = y_train - y_mean
    k = xt @ xt.T
    scale = float(k.diag().mean().clamp_min(1.0))
    eye = torch.eye(k.shape[0], device=k.device)
    alpha = torch.linalg.solve(k + (lam * scale) * eye, y_c)
    return xe @ xt.T @ alpha + y_mean


def r2_mae(pred: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    ss_res = torch.sum((pred - y) ** 2)
    ss_tot = torch.sum((y - y.mean()) ** 2).clamp_min(1e-8)
    r2 = float(1.0 - ss_res / ss_tot)
    mae = float(torch.mean(torch.abs(pred - y)))
    return round(r2, 4), round(mae, 3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=800)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "probe_jepa_latent.json",
    )
    return p.parse_args()


def pre_pool(encoder: nn.Module, spatial: torch.Tensor) -> torch.Tensor:
    feat = spatial
    modules = list(encoder.spatial_cnn.children())
    for module in modules[:-1]:
        feat = module(feat)
    return feat


def main() -> int:
    args = parse_args()
    ids = layer_ids()
    ball_i = ids["balls"]
    device = torch.device("cpu")
    ckpt = resolve_jepa_checkpoint(pin="scripted")
    model, _ = load_jepa_checkpoint(ckpt, device=device)
    model.eval()
    encoder = model.target_encoder

    rng = random.Random(args.seed)
    files = sorted(args.data.glob("*.pt"))
    picked = rng.sample(files, min(args.shards, len(files)))
    spatials: list[np.ndarray] = []
    nonspatials: list[np.ndarray] = []
    targets: list[float] = []
    for path in picked:
        shard = torch.load(path, weights_only=False)
        total = int(shard["spatial_t"].shape[0])
        rows = rng.sample(range(total), min(args.rows, total))
        for row in rows:
            spatial = shard["spatial_t"][row].float().numpy()
            cell = ball_cell(spatial[ball_i])
            if cell is None:
                continue
            spatials.append(spatial)
            nonspatials.append(shard["non_spatial_t"][row].float().numpy())
            targets.append(float(cell[1]))
        del shard

    y = torch.tensor(targets, dtype=torch.float32)
    z_rows = []
    map_rows = []
    batch = 32
    with torch.no_grad():
        for start in range(0, len(spatials), batch):
            sp = torch.from_numpy(np.stack(spatials[start : start + batch]))
            nsp = torch.from_numpy(np.stack(nonspatials[start : start + batch]))
            z_rows.append(encoder(sp, nsp).cpu())
            map_rows.append(pre_pool(encoder, sp).flatten(1).cpu())
    z = torch.cat(z_rows)
    feat = torch.cat(map_rows)

    n = y.shape[0]
    perm = torch.randperm(n)
    cut = int(n * 0.8)
    tr, te = perm[:cut], perm[cut:]
    z_r2, z_mae = r2_mae(ridge_predict(z[tr], y[tr], z[te], args.lam), y[te])
    m_r2, m_mae = r2_mae(ridge_predict(feat[tr], y[tr], feat[te], args.lam), y[te])
    map_sees = m_r2 > z_r2 + 0.1 and m_r2 > 0.2
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(ckpt),
        "n": n,
        "map_dim": int(feat.shape[1]),
        "latent_r2": z_r2,
        "latent_mae": z_mae,
        "map_r2": m_r2,
        "map_mae": m_mae,
        "map_sees_ball_x": map_sees,
        "conclusion": (
            "mapa przed pulą widzi kolumnę piłki, wektor 256 słabiej — głowa na mapie"
            if map_sees
            else "mapa przed pulą też nie czyta kolumny — następny odczyt to kanały współrzędnych"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

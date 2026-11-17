"""Ridge kolumny piłki: uczenie na dwóch shardach, test na trzecim."""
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
from mag_bb.jepa.ball_head import pre_pool_map  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402
from probe_jepa_latent import ridge_predict, r2_mae  # noqa: E402


def rows_from(path: Path, ball_i: int, n: int, seed: int, encoder):
    rng = random.Random(seed)
    shard = torch.load(path, weights_only=False)
    chosen = rng.sample(range(int(shard["spatial_t"].shape[0])), min(n * 2, int(shard["spatial_t"].shape[0])))
    feats = []
    ys = []
    with torch.no_grad():
        batch = []
        for row in chosen:
            spatial = shard["spatial_t"][row].float().numpy()
            cell = ball_cell(spatial[ball_i])
            if cell is None:
                continue
            batch.append(spatial)
            ys.append(float(cell[1]))
            if len(batch) == 32:
                feats.append(pre_pool_map(encoder, torch.from_numpy(np.stack(batch))).cpu())
                batch = []
            if len(ys) >= n:
                break
        if batch:
            feats.append(pre_pool_map(encoder, torch.from_numpy(np.stack(batch))).cpu())
    del shard
    x = torch.cat(feats)
    y = torch.tensor(ys[: x.shape[0]])
    return x[:n], y[:n]


def main() -> int:
    ball_i = layer_ids()["balls"]
    model, _ = load_jepa_checkpoint(resolve_jepa_checkpoint(pin="scripted"), device="cpu")
    encoder = model.target_encoder.eval()
    rng = random.Random(4)
    files = rng.sample(sorted((ROOT / "data" / "jepa" / "transitions").glob("*.pt")), 3)
    xtr, ytr = [], []
    for i, path in enumerate(files[:2]):
        x, y = rows_from(path, ball_i, 600, 10 + i, encoder)
        xtr.append(x)
        ytr.append(y)
    x_train = torch.cat(xtr)
    y_train = torch.cat(ytr)
    x_test, y_test = rows_from(files[2], ball_i, 400, 20, encoder)
    pred = ridge_predict(x_train, y_train, x_test, lam=1.0)
    r2, mae = r2_mae(pred, y_test)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train": [p.name for p in files[:2]],
        "test": files[2].name,
        "cross_shard_r2": r2,
        "cross_shard_mae": mae,
        "transfers": r2 >= 0.5,
    }
    out = ROOT / "runs" / "eval" / "probe_cross_shard.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Kanały współrzędnych przed CNN. Uczy się tylko nowy stem i głowa, enkoder v1 zamrożony."""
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
from mag_bb.jepa.ball_head import CoordBallReadout  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402
from train_ball_head import shift_ball  # noqa: E402


def tail_modules(encoder) -> list[torch.nn.Module]:
    children = list(encoder.spatial_cnn.children())
    return children[2:-1]


def sample_batch(shard, rows: list[int], ball_i: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    spatials = []
    targets = []
    for row in rows:
        spatial = shard["spatial_t"][row].float().numpy()
        future = shard["spatial_tk"][row].float().numpy()
        now = ball_cell(spatial[ball_i])
        later = ball_cell(future[ball_i])
        if now is None or later is None:
            continue
        spatials.append(spatial)
        targets.append([float(now[1]) / 27.0, float(later[1] - now[1]) / 27.0])
    if not spatials:
        return None
    return torch.from_numpy(np.stack(spatials)), torch.tensor(targets, dtype=torch.float32)


def shift_carrier(spatial: np.ndarray, ball_i: int, own_i: int, dx: int) -> np.ndarray:
    out = shift_ball(spatial, ball_i, dx)
    ys, xs = np.where(spatial[ball_i] > 0.5)
    width = out.shape[2]
    for y, x in zip(ys, xs):
        if float(spatial[own_i, int(y), int(x)]) <= 0.5:
            continue
        nx = int(np.clip(int(x) + dx, 0, width - 1))
        out[own_i, int(y), int(x)] = 0.0
        out[own_i, int(y), nx] = 1.0
    return out


def evaluate_shift(readout, tail, shard, ball_i: int, own_i: int, n: int, seed: int) -> dict:
    rng = random.Random(seed)
    rows = rng.sample(range(int(shard["spatial_t"].shape[0])), min(n * 4, int(shard["spatial_t"].shape[0])))
    true_x: list[float] = []
    pred_x: list[float] = []
    closer = 0
    taken = 0
    readout.eval()
    with torch.no_grad():
        for row in rows:
            if taken >= n:
                break
            spatial = shard["spatial_t"][row].float().numpy()
            cell = ball_cell(spatial[ball_i])
            if cell is None:
                continue
            stay = torch.from_numpy(spatial).unsqueeze(0)
            moved = torch.from_numpy(shift_carrier(spatial, ball_i, own_i, 4)).unsqueeze(0)
            ps = float(readout.forward_from_tail(stay, tail)[0, 0]) * 27.0
            pm = float(readout.forward_from_tail(moved, tail)[0, 0]) * 27.0
            true_x.append(float(cell[1]))
            pred_x.append(ps)
            if pm > ps + 0.5:
                closer += 1
            taken += 1
    yt = torch.tensor(true_x)
    yp = torch.tensor(pred_x)
    ss_tot = torch.sum((yt - yt.mean()) ** 2).clamp_min(1e-6)
    r2 = float(1.0 - torch.sum((yp - yt) ** 2) / ss_tot)
    return {
        "n": taken,
        "ball_x_r2": round(r2, 4),
        "shift_closer_rate": round(closer / taken, 4) if taken else None,
    }


def train_once(readout, tail, shards, ball_i: int, lr: float, epochs: int, seed: int) -> tuple[float, int, bool]:
    opt = torch.optim.AdamW(
        list(readout.stem.parameters()) + list(readout.head.parameters()),
        lr=lr,
        weight_decay=0.01,
    )
    rng = random.Random(seed)
    best = float("inf")
    best_state = None
    best_epoch = 0
    rose = False
    for epoch in range(1, epochs + 1):
        readout.train()
        total = 0.0
        steps = 0
        for path in shards:
            shard = torch.load(path, weights_only=False)
            order = list(range(int(shard["spatial_t"].shape[0])))
            rng.shuffle(order)
            order = order[:800]
            for start in range(0, len(order), 32):
                batch = sample_batch(shard, order[start : start + 32], ball_i)
                if batch is None:
                    continue
                spatial, target = batch
                pred = readout.forward_from_tail(spatial, tail)
                loss = F.mse_loss(pred, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach())
                steps += 1
            del shard
        val = total / max(steps, 1)
        if val < best - 1e-5:
            best = val
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in readout.state_dict().items()}
        if epoch > 1 and best_epoch == 1 and val > best:
            rose = True
            break
    if best_state is not None:
        readout.load_state_dict(best_state)
    return best, best_epoch, rose


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "jepa" / "transitions")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "jepa" / "ball_head_coords")
    p.add_argument("--report", type=Path, default=ROOT / "runs" / "eval" / "ball_head_coords.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ids = layer_ids()
    ball_i = ids["balls"]
    own_i = ids["own players"]
    model, _ = load_jepa_checkpoint(resolve_jepa_checkpoint(pin="scripted"), device="cpu")
    encoder = model.target_encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    tail = tail_modules(encoder)
    old = list(encoder.spatial_cnn.children())[0]
    readout = CoordBallReadout()
    with torch.no_grad():
        readout.stem.weight[:, :44].copy_(old.weight)
        readout.stem.weight[:, 44:].zero_()
        readout.stem.bias.copy_(old.bias)
    files = sorted(args.data.glob("*.pt"))
    rng = random.Random(args.seed)
    picked = rng.sample(files, 3)
    train_files, hold_path = picked[:2], picked[2]
    attempts = []
    for lr in (1e-3, 1e-4):
        best, epoch, rose = train_once(readout, tail, train_files, ball_i, lr, args.epochs, args.seed)
        attempts.append({"lr": lr, "best_train": round(best, 6), "best_epoch": epoch, "rose_after_ep1": rose})
        if not rose:
            break
    hold_shard = torch.load(hold_path, weights_only=False)
    hold = evaluate_shift(readout, tail, hold_shard, ball_i, own_i, 200, args.seed + 1)
    del hold_shard
    passes = hold["ball_x_r2"] >= 0.5 and (hold["shift_closer_rate"] or 0) >= 0.7
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "best.pt"
    torch.save({"readout": readout.state_dict(), "in_channels": 46}, ckpt)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shards": [p.name for p in train_files],
        "hold_shard": hold_path.name,
        "attempts": attempts,
        "holdout": hold,
        "passes": passes,
        "checkpoint": str(ckpt),
        "second_divergence": sum(1 for a in attempts if a["rose_after_ep1"]) >= 2,
        "conclusion": (
            "kanały współrzędnych przechodzą zbiór trzymający — ekran 8 gier"
            if passes
            else "kanały współrzędnych nie przechodzą zbioru trzymającego — meczu nie ma"
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Uczy głowę kolumny piłki na zamrożonej mapie v1 i sprawdza zbiór trzymający."""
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
from mag_bb.jepa.ball_head import BallProgressHead, pre_pool_map  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint, resolve_jepa_checkpoint  # noqa: E402


def collect(paths: list[Path], rows: int, seed: int, ball_i: int, encoder) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    feats: list[torch.Tensor] = []
    ys: list[list[float]] = []
    per = max(1, rows // max(1, len(paths)))
    for path in paths:
        shard = torch.load(path, weights_only=False)
        total = int(shard["spatial_t"].shape[0])
        chosen = rng.sample(range(total), min(per, total))
        batch = 32
        with torch.no_grad():
            for start in range(0, len(chosen), batch):
                ids = chosen[start : start + batch]
                spatials = []
                targets = []
                for row in ids:
                    spatial = shard["spatial_t"][row].float().numpy()
                    future = shard["spatial_tk"][row].float().numpy()
                    now = ball_cell(spatial[ball_i])
                    later = ball_cell(future[ball_i])
                    if now is None or later is None:
                        continue
                    spatials.append(spatial)
                    targets.append([float(now[1]) / 27.0, float(later[1] - now[1]) / 27.0])
                if not spatials:
                    continue
                sp = torch.from_numpy(np.stack(spatials))
                feats.append(pre_pool_map(encoder, sp).cpu())
                ys.extend(targets)
        del shard
    return torch.cat(feats), torch.tensor(ys, dtype=torch.float32)


def train_one(feat: torch.Tensor, y: torch.Tensor, lr: float, epochs: int) -> tuple[BallProgressHead, float, int]:
    head = BallProgressHead(feat.shape[1])
    head.feat_mean.copy_(feat.mean(dim=0))
    head.feat_std.copy_(feat.std(dim=0).clamp_min(1e-6))
    opt = torch.optim.AdamW(head.net.parameters(), lr=lr, weight_decay=0.05)
    n = feat.shape[0]
    cut = int(n * 0.9)
    best = float("inf")
    best_state = None
    best_epoch = 0
    rose = False
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(cut)
        for start in range(0, cut, 64):
            idx = perm[start : start + 64]
            pred = head(feat[idx])
            loss = F.mse_loss(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            val = float(F.mse_loss(head(feat[cut:]), y[cut:]))
        if val < best - 1e-5:
            best = val
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        elif epoch == 1 or (best_epoch == 1 and epoch > 1 and val > best):
            rose = epoch > 1 and best_epoch == 1 and val > best
        if epoch > 1 and best_epoch == 1 and val > best:
            rose = True
            break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.rose = rose  # type: ignore[attr-defined]
    return head, best, best_epoch


def shift_ball(spatial: np.ndarray, ball_i: int, dx: int) -> np.ndarray:
    out = spatial.copy()
    ys, xs = np.where(out[ball_i] > 0.5)
    out[ball_i] = 0.0
    width = out.shape[2]
    for y, x in zip(ys, xs):
        out[ball_i, int(y), int(np.clip(int(x) + dx, 0, width - 1))] = 1.0
    return out


def holdout_shift(head: BallProgressHead, encoder, path: Path, ball_i: int, n: int, seed: int) -> dict:
    rng = random.Random(seed)
    shard = torch.load(path, weights_only=False)
    rows = rng.sample(range(int(shard["spatial_t"].shape[0])), min(n * 3, int(shard["spatial_t"].shape[0])))
    stay_x: list[float] = []
    move_x: list[float] = []
    true_x: list[float] = []
    pred_x: list[float] = []
    taken = 0
    with torch.no_grad():
        for row in rows:
            if taken >= n:
                break
            spatial = shard["spatial_t"][row].float().numpy()
            cell = ball_cell(spatial[ball_i])
            if cell is None:
                continue
            taken += 1
            stay = torch.from_numpy(spatial).unsqueeze(0)
            moved = torch.from_numpy(shift_ball(spatial, ball_i, 4)).unsqueeze(0)
            ps = float(head(pre_pool_map(encoder, stay))[0, 0]) * 27.0
            pm = float(head(pre_pool_map(encoder, moved))[0, 0]) * 27.0
            stay_x.append(ps)
            move_x.append(pm)
            true_x.append(float(cell[1]))
            pred_x.append(ps)
    del shard
    yt = torch.tensor(true_x)
    yp = torch.tensor(pred_x)
    ss_res = torch.sum((yp - yt) ** 2)
    ss_tot = torch.sum((yt - yt.mean()) ** 2).clamp_min(1e-6)
    r2 = float(1.0 - ss_res / ss_tot)
    closer = sum(1 for a, b in zip(stay_x, move_x) if b > a + 0.5)
    return {
        "n": taken,
        "ball_x_r2": round(r2, 4),
        "shift_closer": closer,
        "shift_closer_rate": round(closer / taken, 4) if taken else None,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=2400)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "jepa" / "transitions")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "jepa" / "ball_head")
    p.add_argument("--report", type=Path, default=ROOT / "runs" / "eval" / "ball_head_holdout.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ball_i = layer_ids()["balls"]
    model, _ = load_jepa_checkpoint(resolve_jepa_checkpoint(pin="scripted"), device="cpu")
    encoder = model.target_encoder
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    files = sorted(args.data.glob("*.pt"))
    rng = random.Random(args.seed)
    picked = rng.sample(files, 3)
    train_files, hold_file = picked[:2], picked[2]
    feat, y = collect(train_files, args.rows, args.seed, ball_i, encoder)
    attempts = []
    head = None
    for lr in (1e-3, 1e-4):
        head, val, epoch = train_one(feat, y, lr, args.epochs)
        attempts.append({"lr": lr, "best_val": round(val, 6), "best_epoch": epoch, "rose_after_ep1": bool(getattr(head, "rose", False))})
        if not getattr(head, "rose", False):
            break
    assert head is not None
    hold = holdout_shift(head, encoder, hold_file, ball_i, 200, args.seed + 1)
    passes = hold["ball_x_r2"] >= 0.5 and (hold["shift_closer_rate"] or 0) >= 0.7
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "best.pt"
    torch.save({"head": head.state_dict(), "in_dim": int(feat.shape[1])}, ckpt_path)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shards": [p.name for p in train_files],
        "hold_shard": hold_file.name,
        "n_train": int(feat.shape[0]),
        "attempts": attempts,
        "holdout": hold,
        "passes": passes,
        "checkpoint": str(ckpt_path),
        "conclusion": (
            "głowa na zbiorze trzymającym rozróżnia przesunięcie piłki — wchodzi do ekranu 8 gier"
            if passes
            else "głowa poniżej progu odczytu — bez meczu, następny odczyt to kanały współrzędnych"
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

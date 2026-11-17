"""Trening spatial JEPA na shardach scripted. Pin v1 nietknięty.

Zbiór trzymający, zanim ktokolwiek zagra:
  przesunięcie piłki o 4 pola w prawo podnosi odczyt o co najmniej 2,
  a MAE kolumny na obcym shardzie jest co najwyżej 1.5.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import layer_ids  # noqa: E402
from mag_bb.jepa.dataset import MaterializedJepaDataset, filter_shard_paths  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.jepa.spatial import SpatialJEPA, ball_columns, shift_ball  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "jepa" / "transitions")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "jepa" / "spatial_selfplay" / "g00")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-samples", type=int, default=2500)
    p.add_argument("--max-shards", type=int, default=4)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--freeze-encoder", action="store_true", help="Zostaw konwolucje. Uczą się predyktor i głowa kolumny.")
    p.add_argument(
        "--only-substr",
        type=str,
        default="scripted_vs_scripted",
        help="Domyślnie bez shardów drefsante. Postęp i tak liczy self-play.",
    )
    return p.parse_args()


def _pick_shards(data: Path, only: str, max_shards: int, seed: int) -> list[Path]:
    shards = filter_shard_paths(sorted(data.glob("*.pt")), only_substr=only or None, exclude_substr=("random",))
    if len(shards) < 3:
        shards = filter_shard_paths(sorted(data.glob("*.pt")), exclude_substr=("random", "drefsante"))
    if len(shards) < 3:
        raise FileNotFoundError(f"Za mało shardów w {data}")
    rng = random.Random(seed)
    scripted = [p for p in shards if "scripted_vs_scripted" in p.name]
    other = [p for p in shards if p not in scripted]
    rng.shuffle(scripted)
    rng.shuffle(other)
    if scripted and len(other) >= 2:
        tail = other[:2]
        head = (scripted[:1] + other[2:])[: max(1, max_shards - 2)]
        return head + tail
    rng.shuffle(shards)
    return shards[:max_shards]


def _drop_keep_ball(spatial: torch.Tensor, ball_i: int) -> torch.Tensor:
    """Zostaw piłkę, resztę kanałów wyzeruj losowo. Inaczej głowa czyta połowę boiska zamiast piłki."""
    mask = torch.bernoulli(torch.full((spatial.shape[0], spatial.shape[1], 1, 1), 0.3, device=spatial.device))
    mask[:, ball_i] = 1.0
    return spatial * mask


def _shift_loss(model: SpatialJEPA, spatial: torch.Tensor, non_spatial: torch.Tensor, ball_i: int) -> torch.Tensor:
    loss = spatial.new_zeros(())
    _full, local = model.encode_context(spatial, non_spatial)
    now = model.column_from(local)
    fut = model.column_from(model.predict(local))
    for dx in (2, 4):
        moved = shift_ball(spatial, ball_i, dx)
        _col, alive = ball_columns(moved, ball_i)
        _base, had = ball_columns(spatial, ball_i)
        alive = alive & had
        if int(alive.sum()) < 2:
            continue
        _full_s, local_s = model.encode_context(moved, non_spatial)
        d_now = model.column_from(local_s) - now
        d_fut = model.column_from(model.predict(local_s)) - fut
        goal = float(dx) * 0.5
        loss = loss + F.relu(goal - d_now[alive]).mean() + F.relu(goal - d_fut[alive]).mean()
    return loss


def _batch_loss(model: SpatialJEPA, batch, ball_i: int, train: bool) -> tuple[torch.Tensor, float, float]:
    spatial_t, non_spatial_t, spatial_tk, non_spatial_tk = batch
    if train:
        spatial_t = _drop_keep_ball(spatial_t, ball_i)
    full_t, local_t = model.encode_context(spatial_t, non_spatial_t)
    with torch.no_grad():
        target = model.encode_target(spatial_tk, non_spatial_tk)
    pred_map = model.predict(full_t)
    pred_ball = model.predict(local_t)
    loss_map = F.smooth_l1_loss(pred_map, target)
    x_t, m_t = ball_columns(spatial_t, ball_i)
    x_k, m_k = ball_columns(spatial_tk, ball_i)
    loss_ball = spatial_t.new_zeros(())
    if int(m_t.sum()) > 0:
        loss_ball = loss_ball + F.smooth_l1_loss(model.column_from(local_t)[m_t], x_t[m_t])
    if int(m_k.sum()) > 0:
        loss_ball = loss_ball + F.smooth_l1_loss(model.column_from(pred_ball)[m_k], x_k[m_k])
    loss_shift = _shift_loss(model, spatial_t, non_spatial_t, ball_i)
    return loss_map + loss_ball + loss_shift, float(loss_map.detach()), float(loss_ball.detach())


@torch.no_grad()
def holdout(model: SpatialJEPA, shard: Path, ball_i: int, seed: int, device: torch.device) -> dict:
    rng = random.Random(seed)
    blob = torch.load(shard, weights_only=False)
    total = int(blob["spatial_t"].shape[0])
    rows = rng.sample(range(total), min(200, total))
    spatial = blob["spatial_t"][rows].float().to(device)
    non_spatial = blob["non_spatial_t"][rows].float().to(device)
    x, alive = ball_columns(spatial, ball_i)
    model.eval()
    now = model.ball_now(spatial, non_spatial)
    fut = model.ball_future(spatial, non_spatial)
    mae = float((now[alive] - x[alive]).abs().mean()) if int(alive.sum()) else 99.0
    shifted = shift_ball(spatial, ball_i, 4)
    _xs, still = ball_columns(shifted, ball_i)
    both = alive & still
    d_now = model.ball_now(shifted, non_spatial) - now
    d_fut = model.ball_future(shifted, non_spatial) - fut
    def _stat(delta: torch.Tensor) -> tuple[float, float]:
        if int(both.sum()) == 0:
            return 0.0, 0.0
        d = delta[both]
        return float(d.mean()), float((d > 0.5).float().mean())
    mean_now, frac_now = _stat(d_now)
    mean_fut, frac_fut = _stat(d_fut)
    now_ok = mae <= 1.5 and mean_now >= 2.0 and frac_now >= 0.70
    fut_ok = mean_fut >= 2.0 and frac_fut >= 0.70
    if fut_ok and now_ok:
        score_from = "future"
    elif now_ok:
        score_from = "now"
    else:
        score_from = ""
    return {
        "shard": shard.name,
        "n": int(both.sum()),
        "mae_now": round(mae, 4),
        "shift4_mean_now": round(mean_now, 4),
        "shift4_frac_now": round(frac_now, 4),
        "shift4_mean_future": round(mean_fut, 4),
        "shift4_frac_future": round(frac_fut, 4),
        "passes": bool(score_from),
        "score_from": score_from,
    }


def _ckpt(model: SpatialJEPA, args, ball_i: int, epoch: int, val: float, score_from: str) -> dict:
    return {
        "spatial": True,
        "width": args.width,
        "ball_channel": ball_i,
        "epoch": epoch,
        "best_val": val,
        "score_from": score_from,
        "model": model.state_dict(),
        "only_substr": args.only_substr,
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    log(f"Urządzenie: {device}")
    ball_i = layer_ids()["balls"]
    shards = _pick_shards(args.data, args.only_substr, args.max_shards, args.seed)
    hold_shard = shards[-1]
    val_shard = shards[-2]
    train_shards = shards[:-2]
    log(f"Train shardy: {[p.name for p in train_shards]}")
    log(f"Val: {val_shard.name}  holdout: {hold_shard.name}")

    train_ds = MaterializedJepaDataset(train_shards, max_samples=args.max_samples, seed=args.seed)
    val_ds = MaterializedJepaDataset([val_shard], max_samples=max(200, args.max_samples // 5), seed=args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = SpatialJEPA(width=args.width).to(device)
    if args.resume is not None:
        from mag_bb.jepa.spatial import load_spatial

        prev, _resume_ckpt = load_spatial(args.resume, device=device)
        model.load_state_dict(prev.state_dict())
        log(f"Resume: {args.resume}")
    if args.freeze_encoder:
        for p in model.context_encoder.parameters():
            p.requires_grad = False
        trainable = list(model.predictor.parameters()) + list(model.ball_head.parameters())
        log("Encoder zamrożony")
    else:
        trainable = (
            list(model.context_encoder.parameters())
            + list(model.predictor.parameters())
            + list(model.ball_head.parameters())
        )
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    args.out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    best_path = args.out / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            batch = tuple(t.to(device) for t in batch)
            opt.zero_grad(set_to_none=True)
            loss, _map, _ball = _batch_loss(model, batch, ball_i, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_target_encoder()
            total += float(loss.detach())
            n += 1
        train_loss = total / max(n, 1)

        model.eval()
        vtotal = 0.0
        vn = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = tuple(t.to(device) for t in batch)
                loss, _map, _ball = _batch_loss(model, batch, ball_i, False)
                vtotal += float(loss)
                vn += 1
        val_loss = vtotal / max(vn, 1)
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        log(f"ep {epoch}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f}")
        improved = val_loss < best_val - 1e-4
        if improved:
            best_val = val_loss
            best_epoch = epoch
            stale = 0
            torch.save(_ckpt(model, args, ball_i, best_epoch, best_val, ""), best_path)
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                log(f"Stop: val bez poprawy przez {stale} epok")
                break

    if not best_path.is_file():
        torch.save(_ckpt(model, args, ball_i, best_epoch, best_val, ""), best_path)
    best_model, _ = __import__("mag_bb.jepa.spatial", fromlist=["load_spatial"]).load_spatial(best_path, device=device)
    report = holdout(best_model, hold_shard, ball_i, args.seed + 7, device)
    report["best_epoch"] = best_epoch
    report["best_val"] = best_val
    report["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    blob = torch.load(best_path, weights_only=False)
    blob["score_from"] = report["score_from"]
    blob["holdout"] = report
    torch.save(blob, best_path)
    (args.out / "holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"Holdout: {json.dumps(report)}")
    return 0 if report["passes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

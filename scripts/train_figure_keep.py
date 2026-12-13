"""Głowa „piłka zostaje” na figurach i parach. Dwa seedy, drugi shard.

Enkoder v1 nietknięty. Mecz startuje tylko, gdy oba seedy trzymają znak.
"""
from __future__ import annotations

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

from audit_jepa_shards import layer_ids  # noqa: E402
from mag_bb.agents.figure_table import (  # noqa: E402
    EDGE_DIM,
    FIG_DIM,
    MAX_EDGE,
    MAX_FIG,
    KeepHead,
    pack_spatial,
)

OUT = ROOT / "runs" / "eval" / "figure_keep_holdout.json"
CKPT = ROOT / "runs" / "jepa" / "figure_keep" / "keep.pt"


def _same_view(a: np.ndarray, b: np.ndarray, td_i: int) -> bool:
    return bool(np.array_equal(a[td_i] > 0.5, b[td_i] > 0.5))


def _own_ball(spatial: np.ndarray, ids: dict[str, int]) -> str:
    ball = spatial[ids["balls"]] > 0.5
    if not ball.any():
        return "none"
    own = spatial[ids["own players"]] > 0.5
    opp = spatial[ids["opp players"]] > 0.5
    if np.any(ball & own):
        return "us"
    if np.any(ball & opp):
        return "them"
    return "loose"


def _rows_from_shard(path: Path, ids: dict[str, int], limit: int, rng: random.Random):
    shard = torch.load(path, weights_only=False)
    spatial_t = shard["spatial_t"]
    spatial_k = shard["spatial_tk"]
    total = int(spatial_t.shape[0])
    order = list(range(total))
    rng.shuffle(order)
    figs = []
    edges = []
    fig_masks = []
    edge_masks = []
    labels = []
    td_i = ids["own touchdown"]
    for row in order:
        if len(labels) >= limit:
            break
        a = spatial_t[row]
        b = spatial_k[row]
        if torch.is_tensor(a):
            a = a.float().numpy()
            b = b.float().numpy()
        if not _same_view(a, b, td_i):
            continue
        if _own_ball(a, ids) != "us":
            continue
        later = _own_ball(b, ids)
        if later == "none":
            continue
        fig, edge, fig_mask, edge_mask = pack_spatial(a, ids)
        figs.append(fig)
        edges.append(edge)
        fig_masks.append(fig_mask)
        edge_masks.append(edge_mask)
        labels.append(1.0 if later == "us" else 0.0)
    del shard
    if not labels:
        return None
    return (
        torch.from_numpy(np.stack(figs)),
        torch.from_numpy(np.stack(edges)),
        torch.from_numpy(np.stack(fig_masks)),
        torch.from_numpy(np.stack(edge_masks)),
        torch.tensor(labels, dtype=torch.float32),
    )


def _cat(parts):
    return tuple(torch.cat([part[i] for part in parts], dim=0) for i in range(5))


def _rank(pred: torch.Tensor, y: torch.Tensor) -> dict:
    keep = pred[y > 0.5]
    lose = pred[y <= 0.5]
    if keep.numel() == 0 or lose.numel() == 0:
        return {"gap": None, "lose_below_keep_median": None, "n_keep": int(keep.numel()), "n_lose": int(lose.numel())}
    gap = float(keep.mean() - lose.mean())
    med = float(keep.median())
    below = float((lose < med).float().mean())
    return {
        "gap": round(gap, 4),
        "lose_below_keep_median": round(below, 4),
        "n_keep": int(keep.numel()),
        "n_lose": int(lose.numel()),
        "mean_keep": round(float(keep.mean()), 4),
        "mean_lose": round(float(lose.mean()), 4),
    }


def _train_one(seed: int, train, test) -> tuple[KeepHead, dict]:
    torch.manual_seed(seed)
    head = KeepHead()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    fig, edge, fig_mask, edge_mask, y = train
    loss_fn = nn.BCEWithLogitsLoss()
    n = int(y.shape[0])
    for _epoch in range(12):
        order = torch.randperm(n)
        for start in range(0, n, 64):
            batch = order[start : start + 64]
            opt.zero_grad()
            pred = head(fig[batch], edge[batch], fig_mask[batch], edge_mask[batch])
            loss = loss_fn(pred, y[batch])
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        pred = head(test[0], test[1], test[2], test[3])
    report = _rank(pred, test[4])
    report["seed"] = seed
    report["sign_ok"] = bool(
        report["gap"] is not None
        and report["gap"] > 0
        and report["n_keep"] >= 30
        and report["n_lose"] >= 20
        and report["lose_below_keep_median"] >= 0.6
    )
    return head, report


def main() -> int:
    ids = layer_ids()
    if FIG_DIM != 10 or EDGE_DIM != 3 or MAX_FIG != 22 or MAX_EDGE != 48:
        raise RuntimeError("kształt tabeli się rozjechał")
    data = ROOT / "data" / "jepa" / "transitions"
    files = sorted(p for p in data.glob("*.pt") if "random" not in p.name)
    rng = random.Random(3)
    chosen = rng.sample(files, 4)
    train_paths, test_path = chosen[:3], chosen[3]
    train_parts = []
    for path in train_paths:
        part = _rows_from_shard(path, ids, 600, random.Random(3))
        if part is not None:
            train_parts.append(part)
            print(f"TRAIN {path.name} {int(part[4].shape[0])}", flush=True)
    test = _rows_from_shard(test_path, ids, 800, random.Random(4))
    if len(train_parts) < 2 or test is None:
        raise RuntimeError("za mało klatek z naszą piłką")
    train = _cat(train_parts)
    print(
        f"HOLDOUT {test_path.name} n {int(test[4].shape[0])} "
        f"zostaje {int(test[4].sum())} schodzi {int((test[4] == 0).sum())}",
        flush=True,
    )
    head_a, report_a = _train_one(5, train, test)
    head_b, report_b = _train_one(11, train, test)
    match_ok = bool(report_a["sign_ok"] and report_b["sign_ok"])
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    if match_ok:
        torch.save({"net": head_a.state_dict(), "seed": 5}, CKPT)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shards": [p.name for p in train_paths],
        "test_shard": test_path.name,
        "seed_5": report_a,
        "seed_11": report_b,
        "match_ok": match_ok,
        "checkpoint": str(CKPT) if match_ok else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Wartość drive'u kilka kroków do przodu. Dane: scripted z drefsante, nie prob-ev.

Cel to wzrost wyniku drużyny aktywnej między t i t+k (kolumna 16).
Kolumna 27 na tych shardach nie rusza się, więc nie wchodzi do celu.

Werdykt wymaga kilku warunków: dwa seedy i trzy shardy trzymające,
dla sieci i dla odczytu z głębokości piłki. Mecz startuje tylko,
gdy w każdym warunku stany z punktem mają wyższą predykcję.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.competition import competition_conf  # noqa: E402

SCORE_I = 16
SAME_TEAM_I = 8
DATA = ROOT / "data" / "jepa" / "transitions"
OUT = ROOT / "runs" / "jepa" / "drive_value" / "rank.pt"
REPORT = ROOT / "runs" / "eval" / "drive_value_rank.json"
SEEDS = (5, 11)
HOLD_N = 3
TRAIN_N = 4


class DriveValueNet(nn.Module):
    def __init__(self, channels: int, ball_i: int):
        super().__init__()
        self.ball_i = ball_i
        self.trunk = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(16 + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, spatial: torch.Tensor, margin: torch.Tensor) -> torch.Tensor:
        hidden = self.trunk(spatial)
        pooled = hidden.mean(dim=(2, 3))
        ball = spatial[:, self.ball_i]
        weight = ball.flatten(1)
        width = spatial.shape[-1]
        cols = torch.linspace(0, 1, width, device=spatial.device, dtype=spatial.dtype)
        cols = cols.view(1, 1, width).expand(spatial.shape[0], spatial.shape[2], width)
        mass = weight.sum(dim=1).clamp_min(1e-6)
        ball_x = (weight.view(spatial.shape[0], -1, width) * cols).sum(dim=(1, 2)) / mass
        return self.fc(torch.cat([pooled, ball_x.unsqueeze(1), margin.unsqueeze(1)], dim=1)).squeeze(1)


class DepthReadout(nn.Module):
    """Odczyt: głębokość, zużyte pole, nasz gracz na piłce, przeciwnicy obok."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 1)

    def forward(self, feat: torch.Tensor, margin: torch.Tensor) -> torch.Tensor:
        del margin
        return self.fc(feat).squeeze(1)


def _score_delta(now: torch.Tensor, fut: torch.Tensor) -> torch.Tensor:
    return 16.0 * (fut[:, SCORE_I] - now[:, SCORE_I])


def _features(
    spatial: torch.Tensor,
    ball_i: int,
    td_i: int,
    used_i: int,
    own_i: int,
    opp_i: int,
) -> torch.Tensor:
    ball = spatial[:, ball_i]
    flat = ball.flatten(1)
    where = flat.argmax(dim=1)
    width = ball.shape[-1]
    ball_x = (where % width).float()
    own_td = spatial[:, td_i].sum(dim=1)
    own_x = own_td.argmax(dim=1).float()
    gap = (ball_x - own_x).abs() / float(width - 1)
    used = spatial[:, used_i].flatten(1).gather(1, where.unsqueeze(1)).squeeze(1)
    own_at = spatial[:, own_i].flatten(1).gather(1, where.unsqueeze(1)).squeeze(1)
    near = torch.nn.functional.conv2d(
        spatial[:, opp_i : opp_i + 1],
        torch.ones(1, 1, 5, 5, dtype=spatial.dtype),
        padding=2,
    )
    opp_near = near.flatten(1).gather(1, where.unsqueeze(1)).squeeze(1)
    return torch.stack([gap, used, own_at, opp_near], dim=1)


def _rows(
    path: Path,
    limit: int,
    seed: int,
    ball_i: int,
    td_i: int,
    used_i: int,
    own_i: int,
    opp_i: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shard = torch.load(path, weights_only=False)
    now = shard["non_spatial_t"]
    fut = shard["non_spatial_tk"]
    same = now[:, SAME_TEAM_I] == fut[:, SAME_TEAM_I]
    delta = _score_delta(now, fut)
    idx = torch.where(same)[0]
    if idx.numel() == 0:
        del shard
        raise RuntimeError(f"brak wspólnej drużyny w {path.name}")
    rng = random.Random(seed)
    chosen = idx.tolist()
    rng.shuffle(chosen)
    chosen = chosen[:limit]
    pos = [i for i in chosen if float(delta[i]) > 0]
    rest = [i for i in chosen if float(delta[i]) <= 0]
    if len(pos) < len(chosen) // 5:
        extra = [i for i in idx.tolist() if float(delta[i]) > 0 and i not in pos]
        rng.shuffle(extra)
        pos.extend(extra[: max(0, limit // 5 - len(pos))])
    take = (pos + rest)[:limit]
    spatial = shard["spatial_t"][take].float()
    margin = now[take, SCORE_I].float()
    target = delta[take].float()
    feat = _features(spatial, ball_i, td_i, used_i, own_i, opp_i)
    del shard
    return spatial, margin, target, feat


def _rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos = pred[target > 0]
    quiet = pred[target == 0]
    if pos.numel() == 0 or quiet.numel() == 0:
        return pred.sum() * 0.0
    n = 256
    pi = torch.randint(0, pos.numel(), (n,), device=pred.device)
    qi = torch.randint(0, quiet.numel(), (n,), device=pred.device)
    return torch.nn.functional.softplus(quiet[qi] - pos[pi]).mean()


def _fit(net: nn.Module, spatial, margin, target, steps: int, feat=None) -> None:
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    board = feat if feat is not None else spatial
    for _ in range(steps):
        opt.zero_grad()
        loss = _rank_loss(net(board, margin), target)
        loss.backward()
        opt.step()


def _holdout(net: nn.Module, board, margin, target, feat) -> dict:
    net.eval()
    with torch.no_grad():
        pred = net(board, margin)
    pos = target > 0
    zero = target == 0

    def mean(mask: torch.Tensor):
        if int(mask.sum()) == 0:
            return None
        return round(float(pred[mask].mean()), 4)

    pos_m = mean(pos)
    zero_m = mean(zero)
    deep = feat[:, 0] >= (20.0 / 27.0)
    fresh = feat[:, 1] < 0.5
    signal = deep & fresh
    look = signal & zero
    look_m = mean(look)
    enough = int(pos.sum()) >= 15 and int(look.sum()) >= 20
    ranks = pos_m is not None and zero_m is not None and pos_m > zero_m
    splits = pos_m is not None and look_m is not None and pos_m > look_m
    return {
        "n": int(target.shape[0]),
        "n_pos": int(pos.sum()),
        "n_zero": int(zero.sum()),
        "n_neg": int((target < 0).sum()),
        "pred_pos": pos_m,
        "pred_zero": zero_m,
        "pred_lookalike": look_m,
        "deep_fresh_pos": int((signal & pos).sum()),
        "deep_fresh_zero": int(look.sum()),
        "passes": bool(enough and ranks and splits),
    }


def _pack(name: str, seed: int, hold: str, report: dict) -> dict:
    return {"model": name, "seed": seed, "hold": hold, **report}


def main() -> int:
    files = sorted(DATA.glob("*drefsante*.pt"))
    if len(files) < HOLD_N + TRAIN_N:
        raise SystemExit("za mało shardów z drefsante")
    order = files[:]
    random.Random(5).shuffle(order)
    holds = order[:HOLD_N]
    train_files = order[HOLD_N : HOLD_N + TRAIN_N]
    layers = {layer.name(): i for i, layer in enumerate(competition_conf().layers)}
    ball_i = layers["balls"]
    td_i = layers["own touchdown"]
    used_i = layers["used players"]
    own_i = layers["own players"]
    opp_i = layers["opp players"]
    cache: dict[tuple[str, int], tuple] = {}

    def rows(path: Path, seed: int):
        key = (path.name, seed)
        if key not in cache:
            cache[key] = _rows(path, 1200, seed, ball_i, td_i, used_i, own_i, opp_i)
        return cache[key]

    conditions = []
    first_pass_net = None
    for seed in SEEDS:
        chunks = [rows(path, seed) for path in train_files]
        spatial = torch.cat([c[0] for c in chunks])
        margin = torch.cat([c[1] for c in chunks])
        target = torch.cat([c[2] for c in chunks])
        feat = torch.cat([c[3] for c in chunks])
        net = DriveValueNet(spatial.shape[1], ball_i)
        torch.manual_seed(seed)
        _fit(net, spatial, margin, target, steps=40)
        probe = DepthReadout()
        torch.manual_seed(seed)
        _fit(probe, feat, margin, target, steps=200, feat=feat)
        conv_ok = True
        for hold in holds:
            hold_s, hold_m, hold_y, hold_f = rows(hold, 99)
            conv = _holdout(net, hold_s, hold_m, hold_y, hold_f)
            conditions.append(_pack("conv", seed, hold.name, conv))
            conv_ok = conv_ok and conv["passes"]
            conditions.append(
                _pack("depth", seed, hold.name, _holdout(probe, hold_f, hold_m, hold_y, hold_f))
            )
        if conv_ok and first_pass_net is None:
            first_pass_net = net

    groups: dict[str, list[bool]] = {}
    for row in conditions:
        groups.setdefault(row["model"], []).append(row["passes"])
    summary = {
        name: {"n": len(flags), "n_pass": sum(flags), "passes": all(flags)}
        for name, flags in groups.items()
    }
    passes = all(item["passes"] for item in summary.values()) and bool(summary)
    if passes and first_pass_net is not None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"net": first_pass_net.state_dict(), "channels": first_pass_net.trunk[0].in_channels, "ball_i": ball_i},
            OUT,
        )
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shards": [p.name for p in train_files],
        "holds": [p.name for p in holds],
        "seeds": list(SEEDS),
        "conditions": conditions,
        "summary": summary,
        "passes": passes,
        "checkpoint": str(OUT) if passes else None,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "passes": passes}, indent=2), flush=True)
    return 0


def _drive_rows(path: Path, limit: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Etykieta z całej tury na osi k=1: +1 gdy ta drużyna zdobywa punkt, -1 gdy następna tura kończy się punktem rywala."""
    shard = torch.load(path, weights_only=False)
    k1 = torch.where(shard["k"] == 1)[0]
    now = shard["non_spatial_t"]
    team = now[k1, SAME_TEAM_I]
    score = now[k1, SCORE_I]
    flips = torch.where(team[1:] != team[:-1])[0] + 1
    bounds = [0, *flips.tolist(), int(team.shape[0])]
    labels = torch.zeros(team.shape[0])
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        own = score[start:end]
        scored = bool((own[1:] - own[:-1] > 1e-6).any()) if end > start + 1 else False
        they_score = False
        if i + 1 < len(bounds) - 1:
            nxt = score[bounds[i + 1] : bounds[i + 2]]
            they_score = bool((nxt[1:] - nxt[:-1] > 1e-6).any()) if nxt.shape[0] > 1 else False
        if scored:
            labels[start:end] = 1.0
        elif they_score:
            labels[start:end] = -1.0
    pos = torch.where(labels > 0)[0].tolist()
    neg = torch.where(labels < 0)[0].tolist()
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    take = pos[: limit // 2] + neg[: limit // 2]
    if len(take) < 30:
        del shard
        raise RuntimeError(f"za mało tur z punktem w {path.name}")
    pick = torch.tensor(take, dtype=torch.long)
    spatial = shard["spatial_t"][k1[pick]].float()
    margin = score[pick].float()
    target = labels[pick].float()
    del shard
    return spatial, margin, target


def _margin_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos = pred[target > 0]
    neg = pred[target < 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return pred.sum() * 0.0
    n = 256
    pi = torch.randint(0, pos.numel(), (n,), device=pred.device)
    ni = torch.randint(0, neg.numel(), (n,), device=pred.device)
    return torch.nn.functional.softplus(neg[ni] - pos[pi]).mean()


def _margin_holdout(net: nn.Module, spatial, margin, target) -> dict:
    net.eval()
    with torch.no_grad():
        pred = net(spatial, margin)
    pos = target > 0
    neg = target < 0

    def mean(mask: torch.Tensor):
        if int(mask.sum()) == 0:
            return None
        return round(float(pred[mask].mean()), 4)

    pos_m = mean(pos)
    neg_m = mean(neg)
    return {
        "n": int(target.shape[0]),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "pred_pos": pos_m,
        "pred_neg": neg_m,
        "passes": bool(
            pos_m is not None
            and neg_m is not None
            and int(pos.sum()) >= 15
            and int(neg.sum()) >= 15
            and pos_m > neg_m
        ),
    }


def main_margin() -> int:
    files = sorted(DATA.glob("*drefsante*.pt"))
    if len(files) < HOLD_N + TRAIN_N:
        raise SystemExit("za mało shardów z drefsante")
    order = files[:]
    random.Random(5).shuffle(order)
    holds = order[:HOLD_N]
    train_files = order[HOLD_N : HOLD_N + TRAIN_N]
    layers = {layer.name(): i for i, layer in enumerate(competition_conf().layers)}
    ball_i = layers["balls"]
    cache: dict[tuple[str, int], tuple] = {}

    def rows(path: Path, seed: int):
        key = (path.name, seed)
        if key not in cache:
            cache[key] = _drive_rows(path, 1200, seed)
        return cache[key]

    report_path = ROOT / "runs" / "eval" / "drive_value_margin.json"
    out = ROOT / "runs" / "jepa" / "drive_value" / "margin.pt"
    conditions = []
    kept = None
    for seed in SEEDS:
        chunks = [rows(path, seed) for path in train_files]
        spatial = torch.cat([c[0] for c in chunks])
        margin = torch.cat([c[1] for c in chunks])
        target = torch.cat([c[2] for c in chunks])
        net = DriveValueNet(spatial.shape[1], ball_i)
        torch.manual_seed(seed)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        net.train()
        for _ in range(40):
            opt.zero_grad()
            loss = _margin_loss(net(spatial, margin), target)
            loss.backward()
            opt.step()
        seed_ok = True
        for hold in holds:
            hold_s, hold_m, hold_y = rows(hold, 99)
            row = _margin_holdout(net, hold_s, hold_m, hold_y)
            conditions.append({"seed": seed, "hold": hold.name, **row})
            seed_ok = seed_ok and row["passes"]
        if seed_ok and kept is None:
            kept = net
    passes = all(row["passes"] for row in conditions) and bool(conditions)
    if passes and kept is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"net": kept.state_dict(), "channels": kept.trunk[0].in_channels, "ball_i": ball_i},
            out,
        )
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shards": [p.name for p in train_files],
        "holds": [p.name for p in holds],
        "seeds": list(SEEDS),
        "conditions": conditions,
        "passes": passes,
        "checkpoint": str(out) if passes else None,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passes": passes, "conditions": conditions}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "margin":
        raise SystemExit(main_margin())
    raise SystemExit(main())

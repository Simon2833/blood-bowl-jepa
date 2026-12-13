"""Głowa zagrożenia na zamrożonym v1. Dwa seedy, dwa podziały meczów.

Wariant o niższym logitcie ma mieć niższą częstość straty na każdym z czterech sprawdzeń.
Inaczej wagi nie wchodzą do bota.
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

from mag_bb.jepa.ball_head import pre_pool_map  # noqa: E402
from mag_bb.jepa.checkpoint import load_jepa_checkpoint  # noqa: E402
from mag_bb.jepa.danger_head import V1, DangerHead  # noqa: E402

DATA = ROOT / "data" / "jepa" / "danger"
HEAD = ROOT / "runs" / "jepa" / "danger" / "danger.pt"
REPORT = ROOT / "runs" / "eval" / "danger_head_holdout.json"


def _rows() -> list[dict]:
    found = []
    if not DATA.is_dir():
        return found
    for path in sorted(DATA.glob("*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        for row in blob.get("rows", []):
            row = dict(row)
            row["file"] = path.name
            found.append(row)
    return found


def _embed(model, rows: list[dict]) -> torch.Tensor:
    spatial = torch.stack([r["spatial"] for r in rows]).float()
    non_spatial = torch.stack([r["non_spatial"] for r in rows]).float()
    dim = model.context_encoder.non_spatial_dim
    if non_spatial.shape[-1] != dim:
        non_spatial = non_spatial[..., :dim]
    with torch.no_grad():
        return pre_pool_map(model.context_encoder, spatial).detach()


def _fit(feat: torch.Tensor, y: torch.Tensor, seed: int) -> DangerHead:
    torch.manual_seed(seed)
    head = DangerHead(int(feat.shape[1]))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    n = feat.shape[0]
    rng = random.Random(seed)
    for _ in range(80):
        order = list(range(n))
        rng.shuffle(order)
        for start in range(0, n, 32):
            idx = torch.tensor(order[start : start + 32], dtype=torch.long)
            if idx.numel() == 0:
                continue
            loss = loss_fn(head(feat[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head


def _lower_is_safer(scores: list[float], labels: list[int]) -> dict:
    if len(scores) < 4:
        return {"ok": False, "low": None, "high": None, "n": len(scores)}
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    mid = len(order) // 2
    low = [labels[i] for i in order[:mid]]
    high = [labels[i] for i in order[mid:]]
    low_m = sum(low) / len(low)
    high_m = sum(high) / len(high)
    return {
        "ok": low_m < high_m and len(set(labels)) > 1,
        "low": round(low_m, 3),
        "high": round(high_m, 3),
        "n": len(scores),
    }


def _splits(match_ids: list[int]) -> list[tuple[str, set[int]]]:
    ids = sorted(set(match_ids))
    mid = max(1, len(ids) // 2)
    return [
        ("half", set(ids[:mid])),
        ("odd", set(ids[1::2]) or set(ids[:1])),
    ]


def main() -> int:
    rows = _rows()
    payload: dict = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": len(rows),
        "passes": False,
        "checks": [],
    }
    if len(rows) < 8:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload), flush=True)
        return 0

    model, _ = load_jepa_checkpoint(V1)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    feat = _embed(model, rows)
    labels = [int(r["label"]) for r in rows]
    matches = [int(r["match"]) for r in rows]
    y_all = torch.tensor(labels, dtype=torch.float32)
    checks = []
    for name, hold_ids in _splits(matches):
        hold_idx = [i for i, m in enumerate(matches) if m in hold_ids]
        train_idx = [i for i, m in enumerate(matches) if m not in hold_ids]
        if len(hold_idx) < 4 or len(train_idx) < 4:
            checks.append({"split": name, "ok": False, "note": "za malo"})
            continue
        train_x = feat[train_idx]
        train_y = y_all[train_idx]
        for seed in (0, 1):
            head = _fit(train_x, train_y, seed)
            with torch.no_grad():
                scores = head(feat[hold_idx]).tolist()
            hold_y = [labels[i] for i in hold_idx]
            verdict = _lower_is_safer(scores, hold_y)
            verdict["split"] = name
            verdict["seed"] = seed
            checks.append(verdict)
    passes = len(checks) == 4 and all(row.get("ok") for row in checks)
    payload["checks"] = checks
    payload["passes"] = passes
    payload["positives"] = sum(labels)
    if passes:
        head = _fit(feat, y_all, 0)
        HEAD.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": head.state_dict()}, HEAD)
        payload["head"] = str(HEAD)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

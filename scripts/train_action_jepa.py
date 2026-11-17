"""Głowa na zamrożonym enkoderze v1.

Uczy się tylko różnicy: plansza po ruchu kontra plansza bez ruchu.
Punkt ma wyjść wyżej, oddanie piłki niżej. Dwa seedy, dwa podziały meczów.
Pin v1 nietknięty.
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
from mag_bb.jepa.progress import log  # noqa: E402

DATA = ROOT / "data" / "jepa" / "action_cond"
CKPT = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
OUT = ROOT / "runs" / "eval" / "action_jepa_holdout.json"
HEAD = ROOT / "runs" / "jepa" / "action_cond" / "rank.pt"


class _Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _load_rows() -> list[dict]:
    files = sorted(DATA.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    rows = []
    for path in files:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        label = blob["label"]
        kind = "dref" if "drefsante" in path.name else "risk"
        for i in range(label.shape[0]):
            rows.append(
                {
                    "file": path.name,
                    "kind": kind,
                    "label": int(label[i]),
                    "now_s": blob["now_s"][i],
                    "now_n": blob["now_n"][i],
                    "after_s": blob["after_s"][i],
                    "after_n": blob["after_n"][i],
                }
            )
    return rows


def _files(rows: list[dict], kind: str) -> list[str]:
    seen = []
    for row in rows:
        if row["kind"] == kind and row["file"] not in seen:
            seen.append(row["file"])
    return seen


@torch.no_grad()
def _embed(model, rows: list[dict], which: str) -> tuple[torch.Tensor, torch.Tensor]:
    spatial = torch.stack([r[f"{which}_s"] for r in rows]).float()
    non_spatial = torch.stack([r[f"{which}_n"] for r in rows]).float()
    dim = model.context_encoder.non_spatial_dim
    if non_spatial.shape[-1] != dim:
        non_spatial = non_spatial[..., :dim]
    pooled = model.encode_context(spatial, non_spatial)
    fmap = pre_pool_map(model.context_encoder, spatial)
    return pooled, fmap


def _fit(feat_after: torch.Tensor, feat_now: torch.Tensor, y: torch.Tensor, seed: int) -> _Head:
    torch.manual_seed(seed)
    head = _Head(feat_after.shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    pos = (y > 0).nonzero().flatten()
    neg = (y < 0).nonzero().flatten()
    rng = random.Random(seed)
    for _ in range(80):
        ip = torch.tensor(rng.sample(pos.tolist(), min(32, len(pos))), dtype=torch.long)
        inn = torch.tensor(rng.sample(neg.tolist(), min(32, len(neg))), dtype=torch.long)
        pred_pa = head(feat_after[ip])
        pred_pn = head(feat_now[ip])
        pred_na = head(feat_after[inn])
        pred_nn = head(feat_now[inn])
        loss = torch.nn.functional.softplus(pred_pn - pred_pa).mean()
        loss = loss + torch.nn.functional.softplus(pred_na - pred_nn).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


@torch.no_grad()
def _eval(head: _Head, feat_after, feat_now, y) -> dict:
    pred_a = head(feat_after)
    pred_n = head(feat_now)
    pos = y > 0
    neg = y < 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    pos_after = float(pred_a[pos].mean()) if n_pos else 0.0
    pos_now = float(pred_n[pos].mean()) if n_pos else 0.0
    neg_after = float(pred_a[neg].mean()) if n_neg else 0.0
    neg_now = float(pred_n[neg].mean()) if n_neg else 0.0
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_after": pos_after,
        "pos_now": pos_now,
        "neg_after": neg_after,
        "neg_now": neg_now,
        "point_higher": n_pos >= 15 and pos_after > pos_now,
        "giveaway_lower": n_neg >= 10 and neg_after < neg_now,
    }


def _split(rows: list[dict], seed: int, hold_n: int, which: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    chosen = []
    train_files = []
    for kind in ("dref", "risk"):
        files = _files(rows, kind)
        rng.shuffle(files)
        if which == 0:
            hold = files[:hold_n]
        else:
            hold = files[-hold_n:]
        chosen.extend(hold)
        train_files.extend([f for f in files if f not in hold])
    train = [r for r in rows if r["file"] in train_files]
    hold = [r for r in rows if r["file"] in chosen]
    return train, hold


def main() -> int:
    rows = _load_rows()
    if len(rows) < 30:
        log(f"Za mało wierszy: {len(rows)}")
        return 1
    log(f"wiersze {len(rows)} pliki dref {len(_files(rows, 'dref'))} risk {len(_files(rows, 'risk'))}")
    model, _ = load_jepa_checkpoint(CKPT)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    pooled_now, map_now = _embed(model, rows, "now")
    pooled_after, map_after = _embed(model, rows, "after")
    index = {id(r): i for i, r in enumerate(rows)}
    report = {"created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "rows": len(rows), "runs": []}
    saved = None
    for name, after, now in (("prepool", map_after, map_now), ("pooled", pooled_after, pooled_now)):
        for seed in (5, 11):
            for which in (0, 1):
                train, hold = _split(rows, seed, 8, which)
                tr = torch.tensor([index[id(r)] for r in train])
                ho = torch.tensor([index[id(r)] for r in hold])
                y_tr = torch.tensor([r["label"] for r in train])
                y_ho = torch.tensor([r["label"] for r in hold])
                if int((y_tr > 0).sum()) < 15 or int((y_tr < 0).sum()) < 15:
                    log(f"{name} seed {seed} hold {which}: za mało w treningu")
                    continue
                head = _fit(after[tr], now[tr], y_tr, seed + which)
                stats = _eval(head, after[ho], now[ho], y_ho)
                stats.update({"features": name, "seed": seed, "hold": which})
                report["runs"].append(stats)
                ok = stats["point_higher"] and stats["giveaway_lower"]
                log(
                    f"{name} seed {seed} hold {which} +{stats['n_pos']} -{stats['n_neg']} "
                    f"punkt {stats['pos_after']:.3f}/{stats['pos_now']:.3f} "
                    f"oddanie {stats['neg_after']:.3f}/{stats['neg_now']:.3f} "
                    f"{'tak' if ok else 'nie'}"
                )
                if name == "prepool" and ok and saved is None:
                    saved = head.state_dict()
    pre = [r for r in report["runs"] if r["features"] == "prepool"]
    report["passes"] = bool(pre) and all(r["point_higher"] and r["giveaway_lower"] for r in pre)
    report["point_lower"] = bool(pre) and all(not r["point_higher"] for r in pre)
    if report["passes"] and saved is not None:
        HEAD.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": saved, "features": "prepool"}, HEAD)
        report["checkpoint"] = str(HEAD)
    else:
        report["checkpoint"] = None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"passes={report['passes']} zapis {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

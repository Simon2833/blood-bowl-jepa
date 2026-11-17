"""Głowa na zamrożonym v1 dla punktu, dojścia z piłką i oddania.

Mapa przed uśrednieniem. Dwa seedy, dwa podziały plików.
Mecz jest dozwolony tylko gdy każdy podział ma dobry znak.
Pin v1 i rank.pt nietknięte.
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

DATA = ROOT / "data" / "jepa" / "keep_cond"
CKPT = ROOT / "runs" / "jepa" / "v1" / "baseline_jepa" / "best.pt"
OUT = ROOT / "runs" / "eval" / "keep_jepa_holdout.json"
HEAD = ROOT / "runs" / "jepa" / "keep_cond" / "rank.pt"


class _Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _load_rows() -> list[dict]:
    rows = []
    for path in sorted(DATA.glob("*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        label = blob["label"]
        for i in range(label.shape[0]):
            rows.append(
                {
                    "file": path.name,
                    "label": int(label[i]),
                    "now_s": blob["now_s"][i],
                    "now_n": blob["now_n"][i],
                    "after_s": blob["after_s"][i],
                    "after_n": blob["after_n"][i],
                }
            )
    return rows


def _files(rows: list[dict]) -> list[str]:
    seen = []
    for row in rows:
        if row["file"] not in seen:
            seen.append(row["file"])
    return seen


@torch.no_grad()
def _embed(model, rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    spatial_now = torch.stack([r["now_s"] for r in rows]).float()
    spatial_after = torch.stack([r["after_s"] for r in rows]).float()
    return pre_pool_map(model.context_encoder, spatial_now), pre_pool_map(
        model.context_encoder, spatial_after
    )


def _fit(feat_after, feat_now, y, seed: int) -> _Head:
    torch.manual_seed(seed)
    head = _Head(feat_after.shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    point = (y == 1).nonzero().flatten()
    keep = (y == 2).nonzero().flatten()
    give = (y < 0).nonzero().flatten()
    rng = random.Random(seed)
    for _ in range(80):
        loss = torch.zeros(())
        batches = ((point, True), (keep, True), (give, False))
        opt.zero_grad()
        for index, higher in batches:
            if len(index) == 0:
                continue
            pick = torch.tensor(rng.sample(index.tolist(), min(32, len(index))), dtype=torch.long)
            after = head(feat_after[pick])
            now = head(feat_now[pick])
            gap = now - after if higher else after - now
            loss = loss + torch.nn.functional.softplus(gap).mean()
        loss.backward()
        opt.step()
    return head


@torch.no_grad()
def _eval(head: _Head, feat_after, feat_now, y) -> dict:
    after = head(feat_after)
    now = head(feat_now)

    def _pair(mask: torch.Tensor) -> tuple[int, float, float]:
        n = int(mask.sum())
        if n == 0:
            return 0, 0.0, 0.0
        return n, float(after[mask].mean()), float(now[mask].mean())

    n_point, point_after, point_now = _pair(y == 1)
    n_keep, keep_after, keep_now = _pair(y == 2)
    n_give, give_after, give_now = _pair(y < 0)
    return {
        "n_point": n_point,
        "n_keep": n_keep,
        "n_give": n_give,
        "point_after": point_after,
        "point_now": point_now,
        "keep_after": keep_after,
        "keep_now": keep_now,
        "give_after": give_after,
        "give_now": give_now,
        "point_higher": n_point >= 1 and point_after > point_now,
        "keep_higher": n_keep >= 5 and keep_after > keep_now,
        "giveaway_lower": n_give >= 5 and give_after < give_now,
    }


def _split(rows: list[dict], seed: int, which: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    files = _files(rows)
    rng.shuffle(files)
    hold_n = max(1, len(files) // 4)
    hold_files = files[:hold_n] if which == 0 else files[-hold_n:]
    train = [r for r in rows if r["file"] not in hold_files]
    hold = [r for r in rows if r["file"] in hold_files]
    return train, hold


def main() -> int:
    rows = _load_rows()
    n_keep = sum(1 for r in rows if r["label"] == 2)
    n_give = sum(1 for r in rows if r["label"] < 0)
    n_point = sum(1 for r in rows if r["label"] == 1)
    log(f"wiersze {len(rows)} punkt {n_point} dojscie {n_keep} oddanie {n_give}")
    if n_keep < 15 or n_give < 10:
        log("Za mało dojść albo oddań")
        return 1
    model, _ = load_jepa_checkpoint(CKPT)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    feat_now, feat_after = _embed(model, rows)
    index = {id(r): i for i, r in enumerate(rows)}
    report = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": len(rows),
        "n_point": n_point,
        "n_keep": n_keep,
        "n_give": n_give,
        "runs": [],
    }
    saved = None
    for seed in (5, 11):
        for which in (0, 1):
            train, hold = _split(rows, seed, which)
            tr = torch.tensor([index[id(r)] for r in train])
            ho = torch.tensor([index[id(r)] for r in hold])
            y_tr = torch.tensor([r["label"] for r in train])
            y_ho = torch.tensor([r["label"] for r in hold])
            head = _fit(feat_after[tr], feat_now[tr], y_tr, seed + which)
            stats = _eval(head, feat_after[ho], feat_now[ho], y_ho)
            stats.update({"seed": seed, "hold": which, "n_train": len(train), "n_hold": len(hold)})
            report["runs"].append(stats)
            ok = stats["point_higher"] and stats["keep_higher"] and stats["giveaway_lower"]
            log(
                f"seed {seed} hold {which} punkt {stats['n_point']} {stats['point_after']:.3f}/{stats['point_now']:.3f} "
                f"dojscie {stats['n_keep']} {stats['keep_after']:.3f}/{stats['keep_now']:.3f} "
                f"oddanie {stats['n_give']} {stats['give_after']:.3f}/{stats['give_now']:.3f} "
                f"{'tak' if ok else 'nie'}"
            )
            if ok and saved is None:
                saved = head.state_dict()
    report["passes"] = bool(report["runs"]) and all(
        r["point_higher"] and r["keep_higher"] and r["giveaway_lower"] for r in report["runs"]
    )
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

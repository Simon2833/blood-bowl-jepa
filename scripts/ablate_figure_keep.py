"""Ablacja głowy figur: bez krawędzi par i bez bitu piłki.

Ten sam podział shardów co train_figure_keep. Dwa seedy. Wag pinu nie rusza.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import layer_ids  # noqa: E402
from train_figure_keep import _cat, _rows_from_shard, _train_one  # noqa: E402

OUT = ROOT / "runs" / "eval" / "figure_keep_ablation.json"


def _drop_edges(part):
    fig, edge, fig_mask, edge_mask, y = part
    return fig, edge, fig_mask, edge_mask * 0, y


def _drop_ball(part):
    fig, edge, fig_mask, edge_mask, y = part
    blank = fig.clone()
    blank[..., 4] = 0
    return blank, edge, fig_mask, edge_mask, y


def _pair(name: str, train, test) -> dict:
    _a, report_a = _train_one(5, train, test)
    _b, report_b = _train_one(11, train, test)
    return {
        "name": name,
        "seed_5": report_a,
        "seed_11": report_b,
        "both_sign": bool(report_a["sign_ok"] and report_b["sign_ok"]),
    }


def main() -> int:
    ids = layer_ids()
    data = ROOT / "data" / "jepa" / "transitions"
    files = sorted(p for p in data.glob("*.pt") if "random" not in p.name)
    chosen = random.Random(3).sample(files, 4)
    train_paths, test_path = chosen[:3], chosen[3]
    parts = []
    for path in train_paths:
        part = _rows_from_shard(path, ids, 600, random.Random(3))
        if part is not None:
            parts.append(part)
    test = _rows_from_shard(test_path, ids, 800, random.Random(4))
    if len(parts) < 2 or test is None:
        raise RuntimeError("za mało klatek")
    train = _cat(parts)
    full = _pair("z_para_i_pilka", train, test)
    edges = _pair("bez_par", _drop_edges(train), _drop_edges(test))
    ball = _pair("bez_bitu_pilki", _drop_ball(train), _drop_ball(test))
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_shard": test_path.name,
        "full": full,
        "without_edges": edges,
        "without_ball_bit": ball,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

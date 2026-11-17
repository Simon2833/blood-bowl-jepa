"""Jak często piłka zmienia kolumnę między t a t+k, także przy kryciu."""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from botbowl.ai.env import BotBowlEnv  # noqa: E402

from mag_bb.competition import competition_conf  # noqa: E402


def layer_ids() -> dict[str, int]:
    env = BotBowlEnv(env_conf=competition_conf())
    return {layer.name(): i for i, layer in enumerate(env.env_conf.layers)}


def ball_cell(plane: np.ndarray) -> tuple[int, int] | None:
    ys, xs = np.where(plane > 0.5)
    if len(xs) == 0:
        return None
    return int(ys[0]), int(xs[0])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--rows", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "audit_jepa_shards.json",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ids = layer_ids()
    ball_i = ids["balls"]
    own_i = ids["own players"]
    tz_i = ids["opp tackle zones"]
    files = sorted(args.data.glob("*.pt"))
    rng = random.Random(args.seed)
    picked = rng.sample(files, min(args.shards, len(files)))

    n = moved = marked = marked_moved = 0
    for path in picked:
        shard = torch.load(path, weights_only=False)
        spatial_t = shard["spatial_t"]
        spatial_tk = shard["spatial_tk"]
        total = int(spatial_t.shape[0])
        take = min(args.rows, total)
        rows = rng.sample(range(total), take)
        for row in rows:
            a = spatial_t[row]
            b = spatial_tk[row]
            if torch.is_tensor(a):
                a = a.float().numpy()
                b = b.float().numpy()
            cell_t = ball_cell(a[ball_i])
            cell_k = ball_cell(b[ball_i])
            if cell_t is None or cell_k is None:
                continue
            y, x = cell_t
            n += 1
            changed = x != cell_k[1]
            if changed:
                moved += 1
            on_player = float(a[own_i, y, x]) > 0.5
            in_tz = float(a[tz_i, y, x]) > 0.0
            if on_player and in_tz:
                marked += 1
                if changed:
                    marked_moved += 1
        del shard

    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shards": [p.name for p in picked],
        "with_ball": n,
        "ball_x_changed": moved,
        "ball_x_changed_rate": round(moved / n, 4) if n else None,
        "marked": marked,
        "marked_ball_x_changed": marked_moved,
        "marked_ball_x_changed_rate": round(marked_moved / marked, 4) if marked else None,
        "conclusion": (
            "przy kryciu piłka prawie stoi — predyktor nie ma z czego uczyć się wyjścia"
            if marked and marked_moved / marked < 0.05
            else "piłka rusza się także przy kryciu — wina jest w odczycie, nie w braku ruchu w danych"
            if marked
            else "brak klatek z piłką na graczu w strefie"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

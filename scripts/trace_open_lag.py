"""Jedna ósemka open: ile tur po długiej formacji schodzi piłka."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_figure_modes import _play  # noqa: E402
from mag_bb.trace.steps import losses_from  # noqa: E402

OUT = ROOT / "runs" / "eval" / "figure_open_lag.json"


def _lags(steps: list[dict]) -> list[dict]:
    lost = losses_from(steps)
    out = []
    by_step = {(row.get("game"), row.get("step")): i for i, row in enumerate(steps)}
    for loss in lost:
        if loss["actor"] != "us":
            loss["source"] = "przeciwnik"
        index = by_step.get((loss["game"], loss["step"]))
        if index is None:
            continue
        prev = None
        for row in reversed(steps[:index]):
            if row.get("game") != loss["game"]:
                break
            if row["actor"] == "us" and row["source"] == "formation":
                prev = row
                break
        out.append(
            {
                "cause": loss["cause"],
                "source": loss["source"],
                "path_len": None if prev is None else prev.get("path_len"),
                "gfi": None if prev is None else prev.get("gfi"),
                "same_turn": None if prev is None else prev["us_turn"] == loss["us_turn"],
                "turns_after": None if prev is None else int(loss["us_turn"]) - int(prev["us_turn"]),
            }
        )
    return out


def main() -> int:
    steps: list[dict] = []
    scores = []
    for i in range(8):
        rows, us, them, _stats = _play("open", i)
        steps.extend(rows)
        scores.append({"us": us, "them": them})
        print(f"open {i + 1}/8 {us}-{them}", flush=True)
    lags = _lags(steps)
    after = [row["turns_after"] for row in lags if row["turns_after"] is not None]
    long = [row for row in lags if (row["path_len"] or 0) > 3]
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": 8,
        "scores": scores,
        "losses": len(lags),
        "with_prior_formation": len(after),
        "same_turn": sum(1 for row in lags if row["same_turn"]),
        "later_turn": sum(1 for n in after if n > 0),
        "long_path_before_loss": len(long),
        "long_same_turn": sum(1 for row in long if row["same_turn"]),
        "long_later_turn": sum(1 for row in long if (row["turns_after"] or 0) > 0),
        "rows": lags,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Nagraj pary (obs_t, obs_{t+k}) z meczów botów (Bot Bowl V)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.bots.registry import make_bot  # noqa: E402
from mag_bb.jepa.dataset import JepaTransitionDataset  # noqa: E402
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.jepa.recorder import record_match_transitions  # noqa: E402


def parse_ks(raw: str) -> tuple[int, ...]:
    ks = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not ks or any(k <= 0 for k in ks):
        raise argparse.ArgumentTypeError("ks musi być lista dodatnich intów, np. 1,2,3,4,5")
    return ks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", nargs="?", default="scripted", help="Bot home (mecz 1)")
    p.add_argument("away", nargs="?", default="scripted", help="Bot away")
    p.add_argument("--games", type=int, default=50, help="Liczba meczów do nagrania")
    p.add_argument(
        "--ks",
        type=parse_ks,
        default=parse_ks("1,2,3,4,5"),
        help="Horyzonty k (kroki), domyślnie 1,2,3,4,5",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
        help="Katalog na shardy .pt",
    )
    p.add_argument(
        "--heartbeat-sec",
        type=float,
        default=20.0,
        help="Co ile sekund logować postęp w trakcie meczu (domyślnie 20)",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Po nagraniu załaduj dataset i wypisz statystyki",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        home = make_bot(args.home)
        away = make_bot(args.away)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Blad: {e}")
        return 1

    log(
        f"Nagrywanie JEPA: {home.name} vs {away.name} "
        f"(games={args.games}, ks={args.ks}, out={args.out})"
    )
    saved = record_match_transitions(
        home,
        away,
        games=args.games,
        out_dir=args.out,
        ks=args.ks,
        heartbeat_sec=args.heartbeat_sec,
    )
    total_pairs = sum(
        int(torch_load_count(p)) for p in saved
    )
    log(f"Zapisano {len(saved)} shardów, łącznie ~{total_pairs} par.")

    if args.verify:
        ds = JepaTransitionDataset([args.out], ks=args.ks)
        sp, nsp, spk, nspk = ds[0]
        log(
            f"Loader OK: shards={ds.num_shards}, samples={len(ds)}, "
            f"spatial={tuple(sp.shape)}, non_spatial={tuple(nsp.shape)}"
        )
        assert sp.shape == spk.shape and nsp.shape == nspk.shape

    return 0


def torch_load_count(path: Path) -> int:
    import torch

    shard = torch.load(path, weights_only=False)
    return len(shard["k"])


if __name__ == "__main__":
    raise SystemExit(main())

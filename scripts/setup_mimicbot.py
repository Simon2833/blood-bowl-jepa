"""Generuj dane od scripted + trenuj MimicBot (BC) -> models/mimicbot.pt."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIMIC_DIR = ROOT / "external" / "mimicbot-src" / "mimicbot"
MODEL_PATH = MIMIC_DIR / "models" / "mimicbot.pt"


def _ensure_paths() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(MIMIC_DIR))
    os.chdir(MIMIC_DIR)


def generate_data(*, scripted_games: int, random_games: int) -> None:
    """Sekwencyjnie — joblib Parallel nie propaguje DUMP_DATA do workerow."""
    import botbowl
    import scripted_bot  # noqa: WPS433
    from scripted_bot import ScriptedBot  # noqa: WPS433

    scripted_bot.DUMP_DATA = True
    out = Path(scripted_bot.OUT_PATH)
    out.mkdir(parents=True, exist_ok=True)

    ScriptedBot.register_bot()

    game_config = botbowl.load_config("bot-bowl")
    game_config.competition_mode = False
    game_config.pathfinding_enabled = True
    game_config.fast_mode = True
    game_config.debug_mode = False
    ruleset = botbowl.load_rule_set(game_config.ruleset, all_rules=False)
    arena = botbowl.load_arena(game_config.arena)

    def play(agent_1_id: str, agent_2_id: str, n: int) -> None:
        for i in range(n):
            home = botbowl.load_team_by_filename("human", ruleset)
            away = botbowl.load_team_by_filename("human", ruleset)
            home_agent = botbowl.make_bot(agent_1_id)
            away_agent = botbowl.make_bot(agent_2_id)
            game = botbowl.Game(
                str(i),
                home,
                away,
                home_agent,
                away_agent,
                game_config,
                arena=arena,
                ruleset=ruleset,
            )
            game.init()

    print(f"  {scripted_games} meczy scripted vs scripted...")
    play(ScriptedBot.BOT_ID, ScriptedBot.BOT_ID, scripted_games)
    print(f"  {random_games} meczy scripted vs random...")
    play(ScriptedBot.BOT_ID, "random", random_games)

    n_files = len(list(out.glob("*.pt")))
    print(f"Zapisano {n_files} probek w {out}")
    if n_files == 0:
        raise RuntimeError("Brak danych treningowych — sprawdz DUMP_DATA w scripted_bot.py")


def train_bc(*, epochs: int, batch_size: int) -> None:
    import torch
    from mag_bb.bots.loaders import _patch_torch_load  # noqa: WPS433

    _patch_torch_load()
    from behavior_cloning import (  # noqa: WPS433
        get_dataloader,
        get_scripted_dataset,
        setup_model,
        train,
    )
    from scripted_bot import OUT_PATH  # noqa: WPS433

    class _LongActions(torch.utils.data.Dataset):
        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            sp, nsp, act = self.base[idx]
            return sp, nsp, act.long()

    train_ds, valid_ds = get_scripted_dataset(
        paths=[OUT_PATH],
        training_percentage=0.75,
        cache_data=True,
    )
    train_ds = _LongActions(train_ds)
    valid_ds = _LongActions(valid_ds)
    model, loader_train, device = setup_model(train_ds, batch_size=batch_size, num_workers=0)
    loader_valid = get_dataloader(valid_ds, num_workers=0)
    train(
        model,
        device,
        loader_train,
        loader_valid,
        n_epochs=epochs,
        save_path=str(MODEL_PATH),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-data", action="store_true", help="pomin generowanie danych")
    p.add_argument("--skip-train", action="store_true", help="pomin trening BC")
    p.add_argument("--scripted-games", type=int, default=20, help="mecze scripted vs scripted")
    p.add_argument("--random-games", type=int, default=20, help="mecze scripted vs random")
    p.add_argument("--epochs", type=int, default=30, help="epoki BC (200 w oryginale)")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    _ensure_paths()

    if not args.skip_data:
        print(f"Generowanie danych: {args.scripted_games} scripted + {args.random_games} random meczy...")
        generate_data(scripted_games=args.scripted_games, random_games=args.random_games)

    if not args.skip_train:
        print(f"Trening BC: {args.epochs} epok -> {MODEL_PATH}")
        train_bc(epochs=args.epochs, batch_size=args.batch_size)

    if MODEL_PATH.is_file():
        print(f"OK: {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} KB)")
        print("Test: python scripts/play_match.py mimicbot random --games 2")
        return 0

    print(f"Brak wag: {MODEL_PATH}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

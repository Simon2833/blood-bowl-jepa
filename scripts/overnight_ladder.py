"""Nocny łańcuch po ekranie odczytu: blok krycia, potem głowa postępu do rana.

Puls: runs/jepa/overnight_ladder/heartbeat.txt
"""
from __future__ import annotations

import json
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_jepa_shards import ball_cell, layer_ids  # noqa: E402
from mag_bb.jepa.ball_head import ShiftBallNet  # noqa: E402
from train_ball_head_coords import shift_carrier  # noqa: E402

OUT = ROOT / "runs" / "jepa" / "overnight_ladder"
HEART = OUT / "heartbeat.txt"
STATUS = OUT / "status.json"
CKPT = OUT / "progress.pt"
DATA = ROOT / "data" / "jepa" / "transitions"
KRONIKA = ROOT / "docs" / "KRONIKA.md"
HOURS = 8.0


def beat(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(line, flush=True)
    with HEART.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(payload: dict) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def kronika(typ: str, co: str, konfig: str, wynik: str, artefakt: str) -> None:
    text = KRONIKA.read_text(encoding="utf-8")
    numbers = [
        int(line.split("|")[1].strip())
        for line in text.splitlines()
        if line.startswith("| ") and line[2:6].strip().isdigit()
    ]
    nxt = max(numbers) + 1 if numbers else 111
    row = f"| {nxt} | 2026-11-04 | {typ} | {co} | {konfig} | {wynik} | `{artefakt}` |\n"
    needle = "\n---\n\n## 3."
    if needle not in text:
        beat(f"kronika bez kotwicy, wiersz {nxt}")
        return
    text = text.replace(needle, "\n" + row + needle, 1)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Ostatnia aktualizacja:"):
            lines[i] = f"Ostatnia aktualizacja: 2026-11-04 (#{nxt} {typ})."
            break
    KRONIKA.write_text("\n".join(lines) + "\n", encoding="utf-8")
    beat(f"kronika #{nxt}")


def java_count() -> int:
    import subprocess

    cmd = "(Get-CimInstance Win32_Process -Filter \"Name = 'java.exe'\" | Measure-Object).Count"
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True)
    return int(out.strip() or "0")


def td_moved(payload: dict) -> bool:
    return payload["tour_td"] >= 0.30 or payload["dref_td"] <= 1.35


def bar_cleared(payload: dict) -> bool:
    return payload["tour_td"] >= 0.6 and payload["dref_td"] <= 1.2


def screen(games: int, out_name: str, setup) -> dict | None:
    waited = 0
    while java_count() > 0 and waited < 1800:
        beat("czekam na wolną javę")
        time.sleep(60)
        waited += 60
    if java_count() > 0:
        beat("mecz pominięty, java zajęta")
        return None
    from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot
    from mag_bb.bots.registry import make_bot
    from mag_bb.match import run_games

    FormationJepaTourBot.BALL_READOUT = False
    FormationJepaTourBot.FREE_CARRIER = False
    setup(FormationJepaTourBot)
    beat(f"mecz {games}g {out_name}")
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "ball_stats": getattr(tour, "ball_stats", {}),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    path = ROOT / "runs" / "eval" / out_name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    FormationJepaTourBot.FREE_CARRIER = False
    FormationJepaTourBot.BALL_READOUT = False
    beat(
        f"wynik {out_name} WDL {payload['tour_wdl']} TD {payload['tour_td']}:{payload['dref_td']} "
        f"stats {payload['ball_stats'].get('free_taken', 0)}/"
        f"{payload['ball_stats'].get('free_none', 0)} "
        f"readout {payload['ball_stats'].get('readout_taken', 0)}"
    )
    return payload


def confirm_if_moved(payload: dict, mode_setup, stem: str) -> None:
    taken = 0
    if payload is not None:
        stats = payload.get("ball_stats") or {}
        taken = int(stats.get("readout_taken", 0)) + int(stats.get("free_taken", 0))
    if payload is None or taken <= 0 or not td_moved(payload):
        beat(f"{stem} bez ruchu TD, bez meczu albo polityka nie wzięła akcji")
        return
    twenty = screen(20, f"{stem}_20g.json", mode_setup)
    if twenty is None:
        return
    cleared = bar_cleared(twenty)
    kronika(
        "confirm",
        stem,
        "20g, próg tour TD ≥ 0.6 i dref TD ≤ 1.2",
        (
            f"WDL **{twenty['tour_wdl'][0]}-{twenty['tour_wdl'][1]}-{twenty['tour_wdl'][2]}**, "
            f"TD **{twenty['tour_td']}:{twenty['dref_td']}**. "
            + ("Próg jest. Pin zostawiam w pin_ready." if cleared else "Poniżej progu. Pin v1.")
        ),
        f"{stem}_20g.json",
    )
    if cleared:
        (ROOT / "runs" / "eval" / "readout_pin_ready.json").write_text(
            json.dumps(twenty, indent=2), encoding="utf-8"
        )


def load_cache(ball_i: int, n_train: int, n_hold: int):
    import gc

    files = sorted(DATA.glob("*.pt"))
    hold_path = files[-1]
    train_paths = files[:-1]
    rng = random.Random(1)
    bad_path = OUT / "bad_shard.txt"
    bad = bad_path.read_text(encoding="utf-8").strip() if bad_path.is_file() else ""

    def take(path: Path, n: int, seed: int):
        if path.name == bad:
            beat(f"pomijam wadliwy shard {path.name}")
            return []
        bad_path.write_text(path.name, encoding="utf-8")
        shard = torch.load(path, map_location="cpu", weights_only=False)
        total = int(shard["spatial_t"].shape[0])
        rows = random.Random(seed).sample(range(total), min(total, n * 4))
        out = []
        for row in rows:
            spatial = shard["spatial_t"][row].float().numpy()
            future = shard["spatial_tk"][row].float().numpy()
            now = ball_cell(spatial[ball_i])
            later = ball_cell(future[ball_i])
            if now is None or later is None:
                continue
            out.append((np.asarray(spatial, dtype=np.float16), float(now[1]), float(later[1]), int(now[0])))
            if len(out) >= n:
                break
        del shard
        gc.collect()
        bad_path.write_text("", encoding="utf-8")
        return out

    train = []
    for i, path in enumerate(train_paths):
        if len(train) >= n_train:
            break
        try:
            train.extend(take(path, 15, 1000 + i))
        except Exception:
            beat(f"shard {path.name} pominięty\n" + traceback.format_exc())
            bad_path.write_text("", encoding="utf-8")
        if i % 25 == 0:
            beat(f"cache {len(train)} po {path.name}")
    rng.shuffle(train)
    train = train[:n_train]
    try:
        hold = take(hold_path, n_hold, 7)
    except Exception:
        beat("hold shard pominięty\n" + traceback.format_exc())
        hold = train[-n_hold:]
        train = train[:-n_hold]
    beat(f"cache train {len(train)} hold {len(hold)}")
    return train, hold


def still_marked(spatial, ball_i, own_i, tz_i, y, x):
    out = shift_carrier(spatial, ball_i, own_i, 4)
    width = out.shape[2]
    nx = min(width - 1, int(x) + 4)
    old = float(spatial[tz_i, int(y), int(x)])
    out[tz_i, int(y), nx] = max(float(out[tz_i, int(y), nx]), old, 0.125)
    return out


def selectivity(net, frames, ball_i, own_i, tz_i) -> dict:
    net.eval()
    better = 0
    taken = 0
    with torch.no_grad():
        for spatial, x, _fut, y in frames:
            if x + 4 > spatial.shape[2] - 1:
                continue
            if float(spatial[tz_i, int(y), int(x)]) <= 0:
                continue
            board = np.asarray(spatial, dtype=np.float32)
            stay = float(net.forward_future(torch.from_numpy(board).unsqueeze(0))[0])
            clear = shift_carrier(board, ball_i, own_i, 4)
            marked = still_marked(board, ball_i, own_i, tz_i, y, x)
            pc = float(net.forward_future(torch.from_numpy(clear).unsqueeze(0))[0])
            pm = float(net.forward_future(torch.from_numpy(marked).unsqueeze(0))[0])
            taken += 1
            if pc > pm + 0.5 and pc > stay:
                better += 1
    rate = better / taken if taken else 0.0
    return {"n": taken, "clear_beats_marked": round(rate, 4), "passes": bool(taken >= 50 and rate >= 0.70)}


def train_chunk(net, frames, epochs: int, lr: float, ball_i: int, own_i: int, tz_i: int) -> float:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    last = 0.0
    for _epoch in range(epochs):
        random.shuffle(frames)
        total = 0.0
        steps = 0
        batch = []
        for item in frames:
            batch.append(item)
            if len(batch) < 32:
                continue
            boards = np.stack([b[0] for b in batch]).astype(np.float32)
            fut = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            now = torch.tensor([b[1] for b in batch], dtype=torch.float32)
            loss = F.mse_loss(net.forward_future(torch.from_numpy(boards)), fut)
            loss = loss + 0.3 * F.mse_loss(net(torch.from_numpy(boards)), now)
            clears = []
            marked = []
            for spatial, x, _fut, y in batch:
                board = np.asarray(spatial, dtype=np.float32)
                if x + 4 > board.shape[2] - 1 or float(board[tz_i, int(y), int(x)]) <= 0:
                    continue
                clears.append(shift_carrier(board, ball_i, own_i, 4))
                marked.append(still_marked(board, ball_i, own_i, tz_i, y, x))
            if clears:
                pc = net.forward_future(torch.from_numpy(np.stack(clears)))
                pm = net.forward_future(torch.from_numpy(np.stack(marked)))
                loss = loss + F.relu(1.0 - (pc - pm)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
            batch = []
            last = total / max(steps, 1)
    return last


def main() -> int:
    import faulthandler

    OUT.mkdir(parents=True, exist_ok=True)
    fault = open(OUT / "fault.log", "a", encoding="utf-8")
    faulthandler.enable(fault)
    deadline = time.time() + HOURS * 3600
    beat("start drabinki")
    status: dict = {"phase": "blocks"}
    write_status(status)

    def team_only(bot):
        bot.FREE_CARRIER = True
        bot.FREE_CARRIER_FLOOR = 0.33
        bot.FREE_CARRIER_SELF = False

    def with_self(bot):
        bot.FREE_CARRIER = True
        bot.FREE_CARRIER_FLOOR = 0.16
        bot.FREE_CARRIER_SELF = True

    try:
        if (ROOT / "runs" / "eval" / "free_team_8g.json").is_file():
            beat("free_team_8g już jest, pomijam")
            first = None
        else:
            first = screen(8, "free_team_8g.json", team_only)
        if first is not None:
            stats = first["ball_stats"]
            kronika(
                "blok krycia",
                "przy END_TURN blok w zawodnika kryjącego nosiciela, sąsiad, próg zbicia 0.33",
                "8g, jedna java",
                (
                    f"WDL **{first['tour_wdl'][0]}-{first['tour_wdl'][1]}-{first['tour_wdl'][2]}**, "
                    f"TD **{first['tour_td']}:{first['dref_td']}**. "
                    f"Wzięte **{stats.get('free_taken', 0)}/{stats.get('free_none', 0)}**. Pin v1."
                ),
                "free_team_8g.json",
            )
            confirm_if_moved(first, team_only, "free_team")
        if (ROOT / "runs" / "eval" / "free_self_8g.json").is_file():
            beat("free_self_8g już jest, pomijam")
            second = None
        else:
            second = screen(8, "free_self_8g.json", with_self)
        if second is not None:
            stats = second["ball_stats"]
            kronika(
                "blok krycia z nosicielem",
                "ten sam blok, próg 0.16, nosiciel też może bić",
                "8g, jedna java",
                (
                    f"WDL **{second['tour_wdl'][0]}-{second['tour_wdl'][1]}-{second['tour_wdl'][2]}**, "
                    f"TD **{second['tour_td']}:{second['dref_td']}**. "
                    f"Wzięte **{stats.get('free_taken', 0)}/{stats.get('free_none', 0)}**. Pin v1."
                ),
                "free_self_8g.json",
            )
            confirm_if_moved(second, with_self, "free_self")
    except Exception:
        beat("błąd meczu:\n" + traceback.format_exc())

    beat("głowa postępu: zejście ze strefy ma dać większy ruch niż zostanie w kryciu")
    ids = layer_ids()
    ball_i = ids["balls"]
    own_i = ids["own players"]
    tz_i = ids["opp tackle zones"]
    try:
        train, hold = load_cache(ball_i, 1800, 250)
    except Exception:
        beat("błąd cache:\n" + traceback.format_exc())
        return 1
    net = ShiftBallNet(width=32)
    best_rate = -1.0
    played = (ROOT / "runs" / "eval" / "progress_8g.json").is_file()
    if played:
        beat("progress_8g już jest, meczu nie powtarzam")
    chunk = 0
    while time.time() < deadline:
        chunk += 1
        try:
            loss = train_chunk(net, train, 5, 1e-3 if chunk < 40 else 1e-4, ball_i, own_i, tz_i)
            report = selectivity(net, hold, ball_i, own_i, tz_i)
            beat(f"chunk {chunk} loss {loss:.4f} {json.dumps(report)}")
            status = {"phase": "progress", "chunk": chunk, "loss": loss, "selectivity": report}
            write_status(status)
            if report["clear_beats_marked"] > best_rate:
                best_rate = report["clear_beats_marked"]
                torch.save({"net": net.state_dict(), "in_channels": 46, "width": 32, "report": report}, CKPT)
            if report["passes"] and not played:
                played = True
                kronika(
                    "głowa postępu",
                    "predykcja kolumny w t+k, test: zejście ze strefy bije zostanie w kryciu",
                    "próg 70%, n ≥ 50, inny shard",
                    f"clear bije krycie w **{report['clear_beats_marked']:.0%}**, n {report['n']}. Idę na 8 gier. Pin v1.",
                    "overnight_ladder/status.json",
                )

                def use_future(bot, _ckpt=str(CKPT)):
                    bot.BALL_READOUT = True
                    bot.READOUT_CKPT = _ckpt
                    bot.READOUT_MODE = "future"
                    bot.FREE_CARRIER = False

                eight = screen(8, "progress_8g.json", use_future)
                if eight is not None:
                    kronika(
                        "ekran postępu",
                        "ucieczka, gdy głowa widzi większy postęp po zejściu ze strefy",
                        "8g, jedna java",
                        (
                            f"WDL **{eight['tour_wdl'][0]}-{eight['tour_wdl'][1]}-{eight['tour_wdl'][2]}**, "
                            f"TD **{eight['tour_td']}:{eight['dref_td']}**. "
                            f"Odczyt wziął **{eight['ball_stats'].get('readout_taken', 0)}**. Pin v1."
                        ),
                        "progress_8g.json",
                    )
                    confirm_if_moved(eight, use_future, "progress")
        except Exception:
            beat("błąd chunku:\n" + traceback.format_exc())
            time.sleep(20)
    beat("koniec budżetu")
    status["phase"] = "done"
    write_status(status)
    if not played:
        kronika(
            "głowa postępu",
            "trening do rana, próg zejścia ze strefy",
            "70% i n ≥ 50",
            f"Najlepszy stosunek **{best_rate:.0%}**. Progu nie ma, meczu nie ma. Pin v1.",
            "overnight_ladder/status.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

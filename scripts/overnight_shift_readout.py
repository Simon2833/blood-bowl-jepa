"""Nocny łańcuch: odczyt na parach z ruszoną piłką, próg 70%, potem mecz.

Jeden proces. Jak bieg nie wejdzie, startuje następny. Puls:
runs/jepa/overnight_shift/heartbeat.txt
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

OUT_DIR = ROOT / "runs" / "jepa" / "overnight_shift"
HEART = OUT_DIR / "heartbeat.txt"
STATUS = OUT_DIR / "status.json"
CKPT = OUT_DIR / "best.pt"
DATA = ROOT / "data" / "jepa" / "transitions"
KRONIKA = ROOT / "docs" / "KRONIKA.md"
HOURS = 8.0
SHIFTS = (-6, -4, -2, 2, 4, 6)


def beat(msg: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(line, flush=True)
    with HEART.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def kronika(typ: str, co: str, konfig: str, wynik: str, artefakt: str) -> None:
    text = KRONIKA.read_text(encoding="utf-8")
    numbers = []
    for line in text.splitlines():
        if line.startswith("| ") and line[2:5].strip().isdigit():
            numbers.append(int(line.split("|")[1].strip()))
    nxt = max(numbers) + 1 if numbers else 108
    row = (
        f"| {nxt} | 2026-11-04 | {typ} | {co} | {konfig} | {wynik} | `{artefakt}` |\n"
    )
    needle = "\n---\n\n## 3."
    if needle not in text:
        beat(f"kronika: brak kotwicy, wiersz {nxt} tylko w logu")
        return
    text = text.replace(needle, "\n" + row + needle, 1)
    text = text.replace(
        text.splitlines()[7],
        f"Ostatnia aktualizacja: 2026-11-04 (#{nxt} {typ}).",
        1,
    )
    KRONIKA.write_text(text, encoding="utf-8")
    beat(f"kronika #{nxt}")


def java_count() -> int:
    import subprocess

    cmd = "(Get-CimInstance Win32_Process -Filter \"Name = 'java.exe'\" | Measure-Object).Count"
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True)
    return int(out.strip() or "0")


def load_frames(path: Path, ball_i: int, n: int, seed: int) -> list[tuple[np.ndarray, float, float]]:
    beat(f"wczytuję {path.name}")
    shard = torch.load(path, map_location="cpu", weights_only=False)
    total = int(shard["spatial_t"].shape[0])
    rng = random.Random(seed)
    rows = rng.sample(range(total), min(total, n * 3))
    frames: list[tuple[np.ndarray, float, float]] = []
    for row in rows:
        spatial = shard["spatial_t"][row].float().numpy()
        future = shard["spatial_tk"][row].float().numpy()
        now = ball_cell(spatial[ball_i])
        later = ball_cell(future[ball_i])
        if now is None or later is None:
            continue
        frames.append((spatial, float(now[1]), float(later[1])))
        if len(frames) >= n:
            break
    del shard
    beat(f"klatki {len(frames)} z {path.name}")
    return frames


def r2_score(pred: list[float], true: list[float]) -> float:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(true, dtype=np.float64)
    tot = float(((y - y.mean()) ** 2).sum())
    if tot < 1e-6:
        return 0.0
    return float(1.0 - ((p - y) ** 2).sum() / tot)


def holdout_now(net: ShiftBallNet, frames: list, ball_i: int, own_i: int) -> dict:
    net.eval()
    pred: list[float] = []
    true: list[float] = []
    closer = 0
    taken = 0
    with torch.no_grad():
        for spatial, x, _fut in frames:
            if x + 4 > spatial.shape[2] - 1:
                continue
            stay = torch.from_numpy(spatial).unsqueeze(0)
            moved = torch.from_numpy(shift_carrier(spatial, ball_i, own_i, 4)).unsqueeze(0)
            ps = float(net(stay)[0])
            pm = float(net(moved)[0])
            pred.append(ps)
            true.append(x)
            taken += 1
            if pm > ps:
                closer += 1
    rate = closer / taken if taken else 0.0
    return {
        "n": taken,
        "shift_closer_rate": round(rate, 4),
        "ball_x_r2": round(r2_score(pred, true), 4),
        "passes": bool(taken >= 50 and rate >= 0.70 and r2_score(pred, true) >= 0.5),
    }


def holdout_future(net: ShiftBallNet, frames: list) -> dict:
    net.eval()
    correct = 0
    taken = 0
    with torch.no_grad():
        for spatial, x, fut in frames:
            if abs(fut - x) < 1.0:
                continue
            pred = float(net.forward_future(torch.from_numpy(spatial).unsqueeze(0))[0])
            if abs(pred - x) < 0.5:
                continue
            taken += 1
            if (pred - x) * (fut - x) > 0:
                correct += 1
    rate = correct / taken if taken else 0.0
    return {"n": taken, "sign_acc": round(rate, 4), "passes": bool(taken >= 30 and rate >= 0.60)}


def save_net(net: ShiftBallNet, extra: dict) -> None:
    torch.save(
        {"net": net.state_dict(), "in_channels": 46, "width": net.trunk[0].out_channels, **extra},
        CKPT,
    )


def train_now(net, frames, ball_i, own_i, epochs: int, lr: float, tag: str) -> str:
    for p in net.parameters():
        p.requires_grad = False
    for p in list(net.trunk.parameters()) + list(net.now_head.parameters()):
        p.requires_grad = True
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    first_val = None
    rng = random.Random(0)
    for epoch in range(epochs):
        net.train()
        order = list(range(len(frames)))
        rng.shuffle(order)
        total = 0.0
        steps = 0
        batch: list[int] = []
        for index in order:
            batch.append(index)
            if len(batch) < 16:
                continue
            loss = _now_loss(net, frames, batch, ball_i, own_i, rng)
            if loss is None:
                batch = []
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
            batch = []
        val = _now_val(net, frames[:64], ball_i, own_i)
        beat(f"{tag} ep {epoch + 1}/{epochs} loss {total / max(steps, 1):.4f} val {val:.4f}")
        if epoch == 0:
            first_val = val
        elif epoch == 1 and first_val is not None and val > first_val * 1.05:
            return "rose"
    return "ok"


def _now_loss(net, frames, batch, ball_i, own_i, rng):
    stays = []
    moves = []
    xs = []
    dxs = []
    for index in batch:
        spatial, x, _fut = frames[index]
        options = [dx for dx in SHIFTS if 0 <= x + dx <= spatial.shape[2] - 1]
        if not options:
            continue
        dx = rng.choice(options)
        stays.append(spatial)
        moves.append(shift_carrier(spatial, ball_i, own_i, dx))
        xs.append(x)
        dxs.append(float(dx))
    if not stays:
        return None
    stay_t = torch.from_numpy(np.stack(stays))
    move_t = torch.from_numpy(np.stack(moves))
    pred_s = net(stay_t)
    pred_m = net(move_t)
    target_x = torch.tensor(xs, dtype=pred_s.dtype)
    target_dx = torch.tensor(dxs, dtype=pred_s.dtype)
    return F.mse_loss(pred_s, target_x) + F.mse_loss(pred_m - pred_s, target_dx)


def _now_val(net, frames, ball_i, own_i) -> float:
    net.eval()
    losses = []
    with torch.no_grad():
        for spatial, x, _fut in frames:
            if not (0 <= x + 4 <= spatial.shape[2] - 1):
                continue
            stay = torch.from_numpy(spatial).unsqueeze(0)
            moved = torch.from_numpy(shift_carrier(spatial, ball_i, own_i, 4)).unsqueeze(0)
            pred_s = net(stay)
            pred_m = net(moved)
            losses.append(float((pred_s - x) ** 2 + (pred_m - pred_s - 4.0) ** 2))
    net.train()
    return float(np.mean(losses)) if losses else 0.0


def train_future(net, frames, epochs: int, lr: float, tag: str, unfreeze: bool) -> None:
    for p in net.parameters():
        p.requires_grad = False
    params = list(net.fut_head.parameters())
    for p in params:
        p.requires_grad = True
    if unfreeze:
        params = list(net.trunk.parameters()) + params
        for p in net.trunk.parameters():
            p.requires_grad = True
        for p in net.now_head.parameters():
            p.requires_grad = True
        params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = random.Random(1)
    for epoch in range(epochs):
        net.train()
        order = list(range(len(frames)))
        rng.shuffle(order)
        total = 0.0
        steps = 0
        batch: list[int] = []
        for index in order:
            batch.append(index)
            if len(batch) < 16:
                continue
            stays = [frames[i][0] for i in batch]
            futs = [frames[i][2] for i in batch]
            pred = net.forward_future(torch.from_numpy(np.stack(stays)))
            loss = F.mse_loss(pred, torch.tensor(futs, dtype=pred.dtype))
            if unfreeze:
                xs = [frames[i][1] for i in batch]
                now = net(torch.from_numpy(np.stack(stays)))
                loss = loss + F.mse_loss(now, torch.tensor(xs, dtype=now.dtype))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
            batch = []
        beat(f"{tag} ep {epoch + 1}/{epochs} loss {total / max(steps, 1):.4f}")


def screen(games: int, mode: str, out_name: str) -> dict | None:
    waited = 0
    while java_count() > 0 and waited < 1800:
        beat("czekam, bo java.exe już chodzi")
        time.sleep(60)
        waited += 60
    if java_count() > 0:
        beat("mecz pominięty: java nadal zajęta")
        return None
    from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot
    from mag_bb.bots.registry import make_bot
    from mag_bb.match import run_games

    FormationJepaTourBot.BALL_READOUT = True
    FormationJepaTourBot.READOUT_CKPT = str(CKPT)
    FormationJepaTourBot.READOUT_MODE = mode
    beat(f"mecz {games}g mode {mode}")
    tour = make_bot("formation-jepa-tour")
    dref = make_bot("drefsante")
    outcomes = run_games(tour, dref, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    losses = games - wins - draws
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "mode": mode,
        "tour_wdl": [wins, draws, losses],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(tour, "name", ""), getattr(dref, "name", "")],
        "ball_stats": getattr(tour, "ball_stats", {}),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    path = ROOT / "runs" / "eval" / out_name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    FormationJepaTourBot.BALL_READOUT = False
    beat(f"mecz {out_name} WDL {payload['tour_wdl']} TD {payload['tour_td']}:{payload['dref_td']}")
    return payload


def td_moved(payload: dict) -> bool:
    return payload["tour_td"] >= 0.30 or payload["dref_td"] <= 1.35


def bar_cleared(payload: dict) -> bool:
    return payload["tour_td"] >= 0.6 and payload["dref_td"] <= 1.2


def main() -> int:
    deadline = time.time() + HOURS * 3600
    beat("start łańcucha odczytu")
    status: dict = {"phase": "start", "passes_shift": False, "passes_future": False}
    write_status(status)
    ids = layer_ids()
    ball_i = ids["balls"]
    own_i = ids["own players"]
    files = sorted(DATA.glob("*.pt"))
    if len(files) < 3:
        beat("za mało shardów")
        return 1
    train_files = files[:2]
    hold_file = files[2]
    train_frames: list = []
    for i, path in enumerate(train_files):
        train_frames.extend(load_frames(path, ball_i, 800, seed=10 + i))
    hold_frames = load_frames(hold_file, ball_i, 250, seed=99)
    beat(f"train {len(train_frames)} hold {len(hold_frames)}")

    net = ShiftBallNet(width=32)
    diverged = 0
    report = None
    for width, lr, epochs, tag in (
        (32, 1e-3, 8, "now-1e-3"),
        (32, 1e-4, 8, "now-1e-4"),
        (64, 1e-4, 10, "now-w64"),
    ):
        if report and report["passes"]:
            break
        try:
            if width != net.trunk[0].out_channels:
                net = ShiftBallNet(width=width)
            outcome = train_now(net, train_frames, ball_i, own_i, epochs, lr, tag)
            if outcome == "rose":
                diverged += 1
                beat(f"{tag} val w górę po ep. 1, rozjazd {diverged}")
                net = ShiftBallNet(width=32 if diverged >= 2 else width)
                if diverged >= 2:
                    beat("drugi rozjazd z rzędu, jeden bieg na niższym lr")
                    train_now(net, train_frames, ball_i, own_i, 6, 3e-5, "now-po-rozzjezdzie")
            report = holdout_now(net, hold_frames, ball_i, own_i)
            beat(f"holdout {tag} {json.dumps(report)}")
            status["phase"] = tag
            status["holdout_now"] = report
            status["passes_shift"] = report["passes"]
            write_status(status)
            if report["passes"]:
                save_net(net, {"holdout_now": report})
                break
        except Exception:
            beat("błąd treningu now:\n" + traceback.format_exc())

    if report is None:
        beat("brak holdoutu, koniec tej fazy")
        return 1
    kronika(
        "odczyt przesunięcia",
        "mała sieć od zera, strata na parach zostań / piłka przesunięta, enkoder v1 nietknięty",
        "próg: kierunek ≥ 70% i R² ≥ 0.5 na innym shardzie",
        (
            f"kierunek **{report['shift_closer_rate']:.0%}**, R² **{report['ball_x_r2']}**, n {report['n']}. "
            + ("Próg jest. Idę na 8 gier." if report["passes"] else "Progu nie ma. Meczu nie ma, uczę głowę przyszłości.")
            + " Pin v1."
        ),
        "overnight_shift/status.json",
    )

    if report["passes"]:
        try:
            eight = screen(8, "now", "readout_now_8g.json")
            if eight is not None:
                kronika(
                    "ekran odczytu",
                    "ucieczka krytego nosiciela, gdy odczyt widzi piłkę bliżej endzone",
                    "8g, jedna java, BALL_READOUT",
                    f"WDL **{eight['tour_wdl'][0]}-{eight['tour_wdl'][1]}-{eight['tour_wdl'][2]}**, TD **{eight['tour_td']}:{eight['dref_td']}**. Pin v1.",
                    "readout_now_8g.json",
                )
                if td_moved(eight):
                    twenty = screen(20, "now", "readout_now_20g.json")
                    if twenty is not None:
                        cleared = bar_cleared(twenty)
                        kronika(
                            "confirm odczytu",
                            "ten sam odczyt, 20 gier",
                            "próg tour TD ≥ 0.6 i dref TD ≤ 1.2",
                            (
                                f"WDL **{twenty['tour_wdl'][0]}-{twenty['tour_wdl'][1]}-{twenty['tour_wdl'][2]}**, "
                                f"TD **{twenty['tour_td']}:{twenty['dref_td']}**. "
                                + ("Próg 20g jest. Pin zostawiam, plik pin_ready." if cleared else "Poniżej progu. Pin v1.")
                            ),
                            "readout_now_20g.json",
                        )
                        if cleared:
                            (ROOT / "runs" / "eval" / "readout_pin_ready.json").write_text(
                                json.dumps(twenty, indent=2),
                                encoding="utf-8",
                            )
                else:
                    beat("8g bez ruchu TD, flaga zostaje wyłączona")
        except Exception:
            beat("błąd meczu:\n" + traceback.format_exc())

    beat("głowa przyszłości")
    best_future = {"passes": False, "sign_acc": 0.0, "n": 0}
    try:
        train_future(net, train_frames, 8, 1e-3, "fut", unfreeze=False)
        best_future = holdout_future(net, hold_frames)
        beat(f"holdout fut {json.dumps(best_future)}")
        if not best_future["passes"]:
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            train_future(net, train_frames, 6, 1e-4, "fut-unfreeze", unfreeze=True)
            again = holdout_now(net, hold_frames, ball_i, own_i)
            beat(f"po odmrożeniu pnia shift {json.dumps(again)}")
            if not again["passes"] and report["passes"]:
                net.load_state_dict(state)
                beat("odmrożenie zepsuło próg przesunięcia, wracam wagi")
            else:
                best_future = holdout_future(net, hold_frames)
                beat(f"holdout fut po odmrożeniu {json.dumps(best_future)}")
        save_net(net, {"holdout_now": report, "holdout_future": best_future})
    except Exception:
        beat("błąd głowy przyszłości:\n" + traceback.format_exc())

    status["passes_future"] = bool(best_future.get("passes"))
    status["holdout_future"] = best_future
    status["phase"] = "refine"
    write_status(status)
    kronika(
        "głowa przyszłości",
        "druga głowa: kolumna piłki w t+k, pień zamrożony albo krótko odmrożony",
        "znak delty ≥ 60% na klatkach, które naprawdę ruszyły piłkę",
        (
            f"znak **{best_future.get('sign_acc')}**, n {best_future.get('n')}. "
            + ("Próg jest." if best_future.get("passes") else "Progu nie ma.")
            + " Pin v1."
        ),
        "overnight_shift/status.json",
    )

    if best_future.get("passes"):
        try:
            eight = screen(8, "future", "readout_future_8g.json")
            if eight is not None and td_moved(eight):
                screen(20, "future", "readout_future_20g.json")
        except Exception:
            beat("błąd meczu fut:\n" + traceback.format_exc())

    cycle = 0
    while time.time() < deadline:
        cycle += 1
        try:
            extra = load_frames(files[(cycle + 3) % len(files)], ball_i, 400, seed=200 + cycle)
            train_future(net, extra, 2, 1e-4, f"refine-{cycle}", unfreeze=False)
            if cycle % 3 == 0:
                metrics = holdout_future(net, hold_frames)
                beat(f"refine {cycle} {json.dumps(metrics)}")
                status["holdout_future"] = metrics
                status["cycle"] = cycle
                write_status(status)
                if metrics["passes"] and not best_future.get("passes"):
                    best_future = metrics
                    save_net(net, {"holdout_future": metrics})
                    eight = screen(8, "future", "readout_future_8g.json")
                    if eight is not None and td_moved(eight):
                        twenty = screen(20, "future", "readout_future_20g.json")
                        if twenty is not None and bar_cleared(twenty):
                            (ROOT / "runs" / "eval" / "readout_pin_ready.json").write_text(
                                json.dumps(twenty, indent=2),
                                encoding="utf-8",
                            )
        except Exception:
            beat("błąd refine:\n" + traceback.format_exc())
            time.sleep(30)
    beat("koniec budżetu czasu")
    status["phase"] = "done"
    write_status(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

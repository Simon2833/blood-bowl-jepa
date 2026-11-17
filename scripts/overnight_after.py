"""Czeka na koniec treningu, potem sam robi kolejny krok. Bez pytania."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from overnight_ladder import (  # noqa: E402
    CKPT,
    bar_cleared,
    beat,
    java_count,
    kronika,
    td_moved,
)

HEART = ROOT / "runs" / "jepa" / "overnight_ladder" / "heartbeat.txt"
LOCK = ROOT / "runs" / "jepa" / "overnight_ladder" / "after.lock"


def training_finished() -> bool:
    if not HEART.is_file():
        return False
    last_start = -1
    last_end = -1
    for index, line in enumerate(HEART.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.endswith("start drabinki"):
            last_start = index
        if line.endswith("koniec budżetu"):
            last_end = index
    return last_end > last_start


def wait_for_training() -> None:
    beat("po treningu: czekam na koniec budżetu, potem sonda i mecz")
    while not training_finished():
        time.sleep(60)
    beat("trening skończony, zaczynam kolejne kroki")


def play(opponent: str, games: int, out_name: str, setup) -> tuple[dict | None, bool]:
    out = ROOT / "runs" / "eval" / out_name
    if out.is_file():
        beat(f"{out_name} już jest, pomijam")
        return json.loads(out.read_text(encoding="utf-8")), False
    if opponent == "drefsante":
        waited = 0
        while java_count() > 0 and waited < 1800:
            beat("czekam na wolną javę")
            time.sleep(60)
            waited += 60
        if java_count() > 0:
            beat("mecz pominięty, java zajęta")
            return None, False
    from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot
    from mag_bb.bots.registry import make_bot
    from mag_bb.match import run_games

    FormationJepaTourBot.BALL_READOUT = False
    FormationJepaTourBot.FREE_CARRIER = False
    FormationJepaTourBot.ASSIST_MARK = False
    FormationJepaTourBot.READOUT_DRY = False
    FormationJepaTourBot.READOUT_MIN_PROB = 0.5
    setup(FormationJepaTourBot)
    beat(f"mecz {games}g {opponent} {out_name}")
    tour = make_bot("formation-jepa-tour")
    other = make_bot(opponent)
    outcomes = run_games(tour, other, games=games, verbose=False, quiet=True)
    wins = sum(1 for o in outcomes if o.result == "W")
    draws = sum(1 for o in outcomes if o.result == "D")
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "games": games,
        "opponent": opponent,
        "tour_wdl": [wins, draws, games - wins - draws],
        "tour_td": round(sum(o.score_a for o in outcomes) / games, 3),
        "dref_td": round(sum(o.score_b for o in outcomes) / games, 3),
        "names": [getattr(tour, "name", ""), getattr(other, "name", "")],
        "ball_stats": getattr(tour, "ball_stats", {}),
        "scores": [[o.score_a, o.score_b, o.result] for o in outcomes],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    FormationJepaTourBot.ASSIST_MARK = False
    FormationJepaTourBot.BALL_READOUT = False
    FormationJepaTourBot.READOUT_DRY = False
    stats = payload["ball_stats"]
    beat(
        f"wynik {out_name} WDL {payload['tour_wdl']} TD {payload['tour_td']}:{payload['dref_td']} "
        f"assist {stats.get('assist_taken', 0)} readout {stats.get('readout_taken', 0)} "
        f"would {stats.get('readout_would', 0)}"
    )
    return payload, True


def wdl(payload: dict) -> str:
    w, d, loss = payload["tour_wdl"]
    return f"WDL **{w}-{d}-{loss}**, TD **{payload['tour_td']}:{payload['dref_td']}**"


def confirm(payload: dict, setup, stem: str) -> None:
    stats = payload.get("ball_stats") or {}
    taken = int(stats.get("assist_taken", 0)) + int(stats.get("readout_taken", 0))
    if taken <= 0 or not td_moved(payload):
        beat(f"{stem} bez 20g: wzięte {taken}, TD {payload['tour_td']}:{payload['dref_td']}")
        return
    twenty, fresh = play("drefsante", 20, f"{stem}_20g.json", setup)
    if twenty is None or not fresh:
        return
    cleared = bar_cleared(twenty)
    kronika(
        "confirm",
        stem,
        "20g, próg tour TD ≥ 0.6 i dref TD ≤ 1.2, akcja musiała być wzięta",
        wdl(twenty) + (" Próg jest. Pin zostawiam w pin_ready." if cleared else " Poniżej progu. Pin v1."),
        f"{stem}_20g.json",
    )
    if cleared:
        (ROOT / "runs" / "eval" / "readout_pin_ready.json").write_text(
            json.dumps(twenty, indent=2), encoding="utf-8"
        )


def main() -> int:
    if LOCK.is_file():
        beat("kolejny krok już uruchomiony, wychodzę")
        return 0
    LOCK.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), encoding="utf-8")
    wait_for_training()

    def assist(bot):
        bot.ASSIST_MARK = True

    probe, fresh = play("scripted", 2, "assist_probe_2g.json", assist)
    taken = int((probe or {}).get("ball_stats", {}).get("assist_taken", 0)) if probe else 0
    if probe is not None and fresh:
        kronika(
            "sonda asysty",
            "wolny gracz staje przy kryjącym naszego nosiciela, 2g kontra scripted",
            "próg ścieżki 0.5, bez Javy",
            f"Wzięte **{taken}**. " + ("Idę na 8 gier z drefsante." if taken > 0 else "Ruchu nie ma, meczu z drefsante nie ma.") + " Pin v1.",
            "assist_probe_2g.json",
        )
    if taken > 0:
            eight, eight_fresh = play("drefsante", 8, "assist_8g.json", assist)
            if eight is not None and eight_fresh:
                kronika(
                    "asysta przy kryciu",
                    "ten sam ruch, 8g kontra drefsante",
                    "jedna java",
                    wdl(eight) + f" Wzięte **{eight['ball_stats'].get('assist_taken', 0)}**. Pin v1.",
                    "assist_8g.json",
                )
                confirm(eight, assist, "assist")

    def dry(bot):
        bot.BALL_READOUT = True
        bot.READOUT_CKPT = str(CKPT)
        bot.READOUT_MODE = "future"
        bot.READOUT_MIN_PROB = 0.25
        bot.READOUT_DRY = True

    def live(bot):
        bot.BALL_READOUT = True
        bot.READOUT_CKPT = str(CKPT)
        bot.READOUT_MODE = "future"
        bot.READOUT_MIN_PROB = 0.25
        bot.READOUT_DRY = False

    looked, looked_fresh = play("scripted", 2, "readout_dry_2g.json", dry)
    would = int((looked or {}).get("ball_stats", {}).get("readout_would", 0)) if looked else 0
    if looked is not None and looked_fresh:
        would = int(looked["ball_stats"].get("readout_would", 0))
        kronika(
            "sonda ucieczki",
            "głowa postępu, próg ścieżki 0.25, bez wykonania ruchu, 2g kontra scripted",
            "czy w ogóle jest ścieżka bliżej endzone",
            f"Byłoby wzięte **{would}**. " + ("Idę na 8 gier." if would > 0 else "Ścieżki nie ma, meczu nie ma.") + " Pin v1.",
            "readout_dry_2g.json",
        )
    if would > 0:
            eight, eight_fresh = play("drefsante", 8, "readout_p25_8g.json", live)
            if eight is not None and eight_fresh:
                kronika(
                    "ucieczka p=0.25",
                    "głowa postępu wykonuje ścieżkę od 0.25, 8g kontra drefsante",
                    "jedna java",
                    wdl(eight) + f" Wzięte **{eight['ball_stats'].get('readout_taken', 0)}**. Pin v1.",
                    "readout_p25_8g.json",
                )
                confirm(eight, live, "readout_p25")
    beat("kolejne kroki po treningu skończone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

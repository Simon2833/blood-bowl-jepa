# Projekt: Agent AI do Blood Bowl (praca magisterska)

## Cel

Agent w **botbowl** (Bot Bowl V) oparty na **formacjach drużyny** i **JEPA** jako modelu świata do oceny układów.

**Repozytorium:** https://github.com/Simon2833/blood-bowl-jepa (kod; `data/` i `runs/` lokalnie).

## Podejście

```
1. Kandydaci formacji (Wedge / Line / Zone …) — szablony z MimicBot
2. Scorer: heurystyka (+ JEPA delta dla formation-jepa)
3. Wybór formacji → ruch, gdy scripted nie ma akcji taktycznej
```

**JEPA:** uczenie samonadzorowane na parach `(obs_t, obs_{t+k})`; `score_delta` mierzy zgodność predykcji z proxy ruchu formacji.  
**scripted** — bot regułowy MimicBot. **formation-*** — scripted + moduł formacji (+ opcjonalnie JEPA).

## Stan implementacji (2026-12)

| Etap | Status | Artefakty |
|------|--------|-----------|
| Dane JEPA | gotowe (lokalnie) | `data/jepa/transitions/` (~208 shardów) |
| Trening JEPA | v1 zamrożone (kanon); v2 słabszy w grze | `runs/jepa/v1/`, `runs/jepa/v2/` |
| formation-baseline | gotowe | formacje + scripted |
| formation-jepa / -tour / -dref | gotowe | tour: gate 0.02 / path 0.5 / offense_only |
| Ewaluacja | czyste rankingi po #76 i #85 | #87, #279 |
| Hyperopt agenta | zakończony — bez poprawy vs 31:22 | `hyperopt_jepa_agent.json` |
| Tuning tour | pin offense_only zostaje; progu 0,6 / 1,2 z drefsante nikt nie przebił | `tour_gate_config.json` |
| Hybrid | zamknięty bez promocji (#59 #1 na 341, #60 #3 na 284) | kronika #49–#60 |
| Role | zamknięte: 20 gier z drefsante 0,00:1,95 | kronika #282–#284 |
| spatial-zone | najlepszy bot Pythona w #279; poza rejestrem, nie jest pinem | `standings_20g.json` |
| Dokumentacja | w toku | `docs/*` |

[docs/OPERACJE.md](docs/OPERACJE.md) · [docs/KRONIKA.md](docs/KRONIKA.md) · [docs/PRACA.md](docs/PRACA.md)

## Wyniki kanoniczne

Rankingi sprzed #76 są nieważne (`run_matchup` odwracał W/L; #79–#84 to drefsante kontra drefsante, #85).

### Turniej RR 20g (#279) — ostatni czysty ranking

Sześć botów, 20 gier na parę. Plik: `runs/eval/standings_20g.json`.

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **drefsante** | **260** | 173 | 82-14-4 |
| 2 | spatial-zone (g72) | 154 | 95 | 43-25-32 |
| 3 | formation-jepa | 115 | 69 | 30-25-45 |
| 4 | formation-baseline | 109 | 59 | 26-31-43 |
| 5 | scripted | 105 | 64 | 26-27-47 |
| 6 | formation-jepa-tour | 84 | 50 | 20-24-56 |

### Turniej RR 20g (#87) — kanon pięciu botów

Plik: `runs/eval/tournament_v1_identity_20g.json`. drefsante **206** / 134 TD (64-14-2), baseline 96 / 65, tour 94 / 58, jepa 81 / 58, scripted 73 / 44. Drefsante z tourem 18-1-1.

Pin tour: gate=0.02, path=0.5, offense_only. Zostaje, bo próg 0,6 naszego i 1,2 ich przyłożenia z drefsante nie padł. W grudniu pin z drefsante: 0,30:1,75 (1-4-15).

### Pairwise 20g z czerwca (`thesis_report_retrain.json`)

Wynik pomocniczy, niepowtórzony po poprawkach liczenia.

| Agent | vs | W-D-L | Pkt | Pkt przeciwnik | TD |
|-------|-----|-------|-----|----------------|-----|
| **formation-jepa** | **scripted** | **8-7-5** | **31** | **22** | **1.0:0.8** |
| formation-baseline | scripted | 6-7-7 | 25 | 28 | 0.9:0.9 |
| formation-jepa | formation-baseline | 7-8-5 | 29 | 23 | 0.9:0.8 |

Hyperopt (#29): 1456 konfiguracji — najlepszy confirm **26:26**, bez poprawy względem 31:22.  
v2: niższy val loss, gorsza gra vs scripted — **v1 pozostaje kanoniczne**.

Hybrid (#59–#60) i role (#282–#284) zamknięte bez promocji. Agent turniejowy: `formation-jepa-tour`. Najlepszy bot Pythona w czystym RR to spatial-zone (#279), poza rejestrem.

## Komendy

```powershell
python scripts/check_bots.py
python scripts/play_match.py formation-jepa scripted --games 8
python scripts/eval_tournament.py --games 20 --out runs/eval/tournament_v1_20g.json
python scripts/eval_jepa_report.py --games 20 --skip-drefsante --out runs/eval/thesis_report_retrain.json
```

Pełna lista: [docs/OPERACJE.md](docs/OPERACJE.md).

## Metryki

- **Główna:** turniej RR — PktT + SumTD  
- **Pomocnicza:** pairwise W/D/L vs `scripted`, `drefsante`  
- **Ablation:** baseline vs jepa vs scripted  

## Zasoby

- [botbowl](https://njustesen.github.io/botbowl/)
- [I-JEPA](https://arxiv.org/abs/2301.08243)
- [MimicBot](https://arxiv.org/abs/2108.09478)
- [drefsante](https://drefsante.blogspot.com/)

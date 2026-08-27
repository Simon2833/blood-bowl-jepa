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

## Stan implementacji (2026-08)

| Etap | Status | Artefakty |
|------|--------|-----------|
| Dane JEPA | gotowe (lokalnie) | `data/jepa/transitions/` (~208 shardów) |
| Trening JEPA | v1 zamrożone (kanon); v2 słabszy w grze | `runs/jepa/v1/`, `runs/jepa/v2/` |
| formation-baseline | gotowe | formacje + scripted |
| formation-jepa / -tour / -dref | gotowe | tour: gate 0.02 / path 0.5 / offense_only |
| Ewaluacja | gotowe | turniej RR 20g (#47) = metryka główna |
| Hyperopt agenta | zakończony — bez poprawy vs 31:22 | `hyperopt_jepa_agent.json` |
| Tuning tour | zakończony — pin offense_only (#47) | `tour_gate_config.json` |
| Hybrid formations | eksperyment zamknięty (#49–#55): wygrana RR bez ruchów formacji | `hybrid_*.json`, `tune_hybrid_gate*.json` |
| Dokumentacja | w toku | `docs/*` |

[docs/OPERACJE.md](docs/OPERACJE.md) · [docs/KRONIKA.md](docs/KRONIKA.md) · [docs/PRACA.md](docs/PRACA.md)

## Wyniki kanoniczne

### Turniej RR 20g (#47) — metryka główna

| # | Bot | PktT | SumTD |
|---|-----|------|-------|
| 1 | **formation-jepa** | **137** | 72 |
| 2 | **formation-jepa-tour** | **128** | 72 |
| 3 | drefsante | ~100 | — |
| 4+ | scripted, baseline | <100 | — |

- Pin tour: gate=0.02, path=0.5, offense_only  
- H2H tour vs drefsante w turnieju: ok. remis (10W–1D–9L)

### Pairwise 20g (`thesis_report_retrain.json`)

| Agent | vs | W-D-L | Pkt | Pkt przeciwnik | TD |
|-------|-----|-------|-----|----------------|-----|
| **formation-jepa** | **scripted** | **8-7-5** | **31** | **22** | **1.0:0.8** |
| formation-baseline | scripted | 6-7-7 | 25 | 28 | 0.9:0.9 |
| formation-jepa | formation-baseline | 7-8-5 | 29 | 23 | 0.9:0.8 |

Hyperopt (#29): 1456 konfiguracji — najlepszy confirm **26:26**, bez poprawy względem 31:22.  
v2: niższy val loss, gorsza gra vs scripted — **v1 pozostaje kanoniczne**.

Hybrid (#53–#55): A/B potwierdza wygraną przez pomijanie residual moves scripted; tuning gate 0/20 cfg z ruchami formacji — ścieżka zamknięta. Agent turniejowy: `formation-jepa-tour`.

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

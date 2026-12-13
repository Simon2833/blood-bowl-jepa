# Blood Bowl — formacje + JEPA

Agent do [botbowl](https://njustesen.github.io/botbowl/) (Bot Bowl V): wybór formacji drużyny wspomagany modelem świata JEPA.

**Repozytorium:** https://github.com/Simon2833/blood-bowl-jepa

### Wyniki

Metryka: turniej RR, PktT = 3W+D, tie-break SumTD. Pin zostaje `formation-jepa-tour` (gate 0.02, path 0.5, offense_only). Rankingi sprzed #76 są nieważne: `run_matchup` odwracał wygrane na nieparzystych meczach, a #79–#84 to drefsante grający sam ze sobą (#85).

Ostatni czysty ranking, #279, 6 botów, 20 gier na parę (`runs/eval/standings_20g.json`):

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **drefsante** | **260** | 173 | 82-14-4 |
| 2 | spatial-zone (g72) | 154 | 95 | 43-25-32 |
| 3 | formation-jepa | 115 | 69 | 30-25-45 |
| 4 | formation-baseline | 109 | 59 | 26-31-43 |
| 5 | scripted | 105 | 64 | 26-27-47 |
| 6 | formation-jepa-tour | 84 | 50 | 20-24-56 |

Drugi czysty ranking, #87, sam kanon pięciu botów, 20 gier na parę (`runs/eval/tournament_v1_identity_20g.json`): drefsante **206** / 134 TD (64-14-2), baseline 96 / 65, tour 94 / 58, jepa 81 / 58, scripted 73 / 44. Drefsante z tourem 18-1-1, przyłożenia 1,45:0,15.

Drefsante wygrywa prawie każdy mecz z naszymi botami. Pin jest ostatni w #279. Najlepszy bot Pythona to spatial-zone. Pin się nie zmienił, bo próg wejścia wymaga co najmniej 0,6 naszego przyłożenia i co najwyżej 1,2 ich przyłożenia na mecz z drefsante, a tego nie osiągnął żaden bot. W grudniu pin z drefsante ma **0,30:1,75** (1-4-15, #282).

**Pairwise z czerwca (pomocniczy, niepowtórzony):** `formation-jepa` vs `scripted` **31:22** (20 gier, `baseline_jepa/best.pt`).

Zamknięte i bez promocji:

- Hybrid `exec_split_33`: jedna pięćdziesiątka #1 (PktT 341, #59), następna #3 (284, #60), H2H przegrywa.
- `formation-jepa-roles` w 20 grach z drefsante ma **0,00:1,95** (0-0-20). Poza `TOURNAMENT_BOTS`. Głowa zagrożenia nie weszła: holdout 2/4, wag nie ma.

Szczegóły: [docs/KRONIKA.md](docs/KRONIKA.md) · [docs/WYNIKI.md](docs/WYNIKI.md) · [docs/PRACA.md](docs/PRACA.md) · [docs/OPERACJE.md](docs/OPERACJE.md)

---

## Co jest w repozytorium

W Git są kod, dokumentacja i `external/`. Poza repozytorium (limit rozmiaru / lokalne artefakty):

| Ścieżka | Orientacyjny rozmiar | Zawartość |
|---------|----------------------|-----------|
| `data/jepa/transitions/` | ~250 GB | shardy treningowe `(obs_t, obs_{t+k})` |
| `runs/jepa/` | setki MB | checkpointy `.pt`, wykresy loss |
| `runs/eval/` | MB | raporty JSON z ewaluacji |
| `.venv/` | ~800 MB | środowisko Python |
| `external/drefsante/*.jar` | ~15 MB | silnik Java drefsante |
| `external/mimicbot-src/**/models/*.pt` | MB | wagi MimicBot |

### Setup (Windows, Python 3.11)

```powershell
git clone https://github.com/Simon2833/blood-bowl-jepa.git
cd blood-bowl-jepa
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/setup_drefsante.py
python scripts/setup_mimicbot.py   # opcjonalnie
python scripts/check_bots.py
```

Jeśli masz lokalną kopię z danymi, skopiuj ręcznie: `data/jepa/transitions/`, `runs/jepa/v1/`, wybrane pliki z `runs/eval/`.

### Dane i trening

v2 nie nadpisuje zamrożonego v1.

```powershell
python scripts/record_jepa_data.py scripted scripted --games 50
python scripts/record_jepa_data.py scripted drefsante --games 30
python scripts/stats_jepa_data.py
python scripts/freeze_jepa_v1.py
python scripts/pipeline_jepav2.py
```

Starsza ścieżka (fine-tune pod drefsante):

```powershell
python scripts/pipeline_jepa.py --record-drefsante 20
python scripts/train_jepa.py --data data/jepa/transitions --exclude-random --prefer-substr drefsante
```

### Ewaluacja

Metryka główna: turniej RR (`scripts/eval_tournament.py`) — PktT (3–1–0) i SumTD. Wymaga checkpointu w `runs/jepa/v1/` albo pinu.

```powershell
python scripts/eval_tournament.py --games 20 --out runs/eval/tournament_v1_20g.json
python scripts/play_match.py formation-jepa-tour scripted --games 8
python scripts/eval_roles.py --games 8
python scripts/eval_jepa_report.py --games 20 --skip-drefsante --out runs/eval/thesis_report_retrain.json
python scripts/eval_ablation.py --games 4 --out runs/eval/ablation_final.json
```

Skład szkicu pracy, po ewaluacji:

```powershell
python scripts/build_thesis_summary.py
python scripts/export_thesis_master_tex.py --full
```

Szczegóły komend: [docs/OPERACJE.md](docs/OPERACJE.md).

### Konwencje nazw artefaktów

| Co | Wzorzec | Przykład |
|----|---------|----------|
| Wpis kroniki | `#N` + data + typ + wynik | `#284 role domknięcie` |
| Run treningu | `runs/jepa/v2/YYYYMMDD_HHMMSS/` | `runs/jepa/v2/20260623_114209/` |
| Raport eval | `runs/eval/<cel>_<kontekst>.json` | `standings_20g.json` |
| Eksperymenty v2+ | katalog `v2/` — bez nadpisywania `v1/` | `pipeline_jepav2.py` |

## Boty

| Bot | Rola |
|-----|------|
| `formation-jepa` | formacje + JEPA (v1 baseline) |
| `formation-jepa-tour` | pin (gate 0.02, path 0.5, offense_only); w #279 ostatni |
| `spatial-zone` | g72 i wyjście ze strefy; tylko `scripts/eval_standings_20g.py`, poza rejestrem; w #279 drugi |
| `formation-jepa-roles` | role po uwagach; sprawdzony, poza zestawem turniejowym |
| `formation-hybrid-jepa` | unified pool; sprawdzony, bez promocji |
| `formation-jepa-dref` | wariant vs drefsante |
| `formation-baseline` | ablation bez JEPA |
| `scripted` | bot referencyjny (MimicBot) |
| `drefsante` | bot referencyjny (Java) |

```powershell
python scripts/play_match.py formation-jepa scripted --games 8
python scripts/play_match.py formation-jepa-tour scripted --games 8
python scripts/eval_roles.py --games 8 --opponent drefsante
```

## Struktura

```
blood-bowl-jepa/
  PROJEKT.md
  docs/                 # kronika, operacje, szkice rozdziałów
  scripts/              # trening, ewaluacja, mecze
  src/mag_bb/           # agenci, JEPA, ewaluacja
  data/jepa/transitions/  # lokalnie
  runs/jepa/, runs/eval/  # lokalnie
  external/             # drefsante, mimicbot-src
```

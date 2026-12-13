# Blood Bowl — formacje + JEPA

Agent do [botbowl](https://njustesen.github.io/botbowl/) (Bot Bowl V): wybór formacji drużyny wspomagany modelem świata JEPA.

**Repozytorium:** https://github.com/Simon2833/blood-bowl-jepa

### Wyniki

Metryka główna: turniej RR (`tournament_v1`, 5 botów, 20 gier/parę, #47). PktT = 3W+D, tie-break SumTD. Plik: `runs/eval/tournament_v1_20g_situational.json`.

Pin: `formation-jepa-tour`, gate 0.02, path 0.5, offense_only.

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **formation-jepa** | **137** | 82 | 39-20-21 |
| 2 | **formation-jepa-tour** | **128** | 72 | 35-23-22 |
| 3 | formation-baseline | 106 | 72 | 27-25-28 |
| 4 | drefsante | 106 | 69 | 32-10-38 |
| 5 | scripted | 73 | 48 | 17-22-41 |

**vs drefsante:** w RR jepa i tour są wyżej (137 / 128 vs 106 PktT). Head-to-head tour vs drefsante jest blisko remisu (8g 4–4; 20g 10–0–10; 50g **21–8–21**, punkty 71:71) — przewaga turniejowa to głównie punkty vs słabszych botów, nie systematyczna wygrana H2H.

**Pairwise (pomocniczy, v1):** `formation-jepa` vs `scripted` **31:22** (20 gier, `baseline_jepa/best.pt`). Po nowym treningu liczby mogą się różnić.

Po confirmie pinu doszły dwa zamknięte eksperymenty. Żaden nie wszedł jako agent turniejowy.

- Hybrid `exec_split_33` wygrał jedną pięćdziesiątkę (#59, PktT 341) i przegrał następną (#60, PktT 284) oraz H2H z tourem i drefsante.
- `formation-jepa-roles` (safety, marker, klatka, outlet, press) w 20 grach z drefsante ma **0,00:1,95** (0-0-20). Nie jest w `TOURNAMENT_BOTS`. Głowa zagrożenia nie weszła: holdout 2/4, wag nie ma.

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
| Raport eval | `runs/eval/<cel>_<kontekst>.json` | `tournament_v1_20g_situational.json` |
| Eksperymenty v2+ | katalog `v2/` — bez nadpisywania `v1/` | `pipeline_jepav2.py` |

## Boty

| Bot | Rola |
|-----|------|
| `formation-jepa` | formacje + JEPA (v1 baseline) |
| `formation-jepa-tour` | pin turniejowy (gate 0.02, path 0.5, offense_only) |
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

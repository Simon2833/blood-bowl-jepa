# Rozdział: Implementacja systemu (szkic do pracy)

> Powiązane: [METODOLOGIA.md](METODOLOGIA.md) · [JEPA.md](JEPA.md) (plan techniczny) · [BOTS.md](BOTS.md)

---

## 5.1. Struktura repozytorium

Implementacja podzielona na pakiet Python `mag_bb`, skrypty CLI oraz artefakty eksperymentalne:

```
blood-bowl-jepa/
├── src/mag_bb/           # logika agentów, JEPA, ewaluacja
│   ├── agents/           # formation-baseline, formation-jepa, scorer
│   ├── jepa/             # model, dataset, nagrywanie
│   ├── bots/             # rejestr botów botbowl
│   ├── eval/             # tabele pod pracę
│   ├── match.py          # uruchamianie meczów
│   └── competition.py    # config Bot Bowl V
├── scripts/              # record, train, eval, eksport LaTeX
├── external/
│   ├── mimicbot-src/     # ScriptedBot, default_formations
│   └── drefsante/        # bot Java (opcjonalnie)
├── data/jepa/transitions/  # shardy .pt (nie w git)
└── runs/                 # checkpointy, raporty JSON, tabele .tex
```

Zależności: Python 3.11, `botbowl` (Bot Bowl V), PyTorch. Środowisko: `py -3.11 -m venv .venv` + `pip install -r requirements.txt`.

---

## 5.2. Przepływ danych i decyzji

```mermaid
flowchart TB
    subgraph offline [Faza offline]
        M[Mecze botów scripted / drefsante]
        R[RecordingAgent w act]
        S[Shardy .pt obs_t, obs_t+k]
        T[train_jepa.py SSL]
        CKPT[best.pt]
        M --> R --> S --> T --> CKPT
    end

    subgraph online [Faza gry agenta]
        G[Stan gry Game]
        SC[ScriptedBot plan akcji]
        F{Plan kończy się END_TURN?}
        HF[Heurystyka formacji h]
        JD[JEPA score_delta j]
        PK[Wybór formacji tie_break / blend]
        MV[Ruch pathfinding do slotów]
        G --> SC
        SC --> F
        F -->|nie| ACT[Wykonaj akcję scripted]
        F -->|tak| HF
        HF --> JD
        JD --> PK
        PK --> MV
        CKPT -.-> JD
    end
```

**Kluczowa decyzja projektowa:** JEPA nie wybiera akcji z maski ~8117 możliwości. Działa wyłącznie w module **wyboru formacji**, gdy scripted nie ma sensownej akcji taktycznej na daną turę.

---

## 5.3. Moduł formacji (`agents/formations.py`)

### 5.3.1. Kandydaci

Sześć formacji z biblioteki MimicBot (`default_formations.py`):

| Faza | Formacje |
|------|----------|
| Ofensywa | Wedge, Line, Heavy Flank |
| Obrona | Zone, Spread, Chevron |

`assign_players_to_formation` mapuje wolnych zawodników na sloty siatki formacji (odwrócenie osi X dla drużyny away).

### 5.3.2. Scorer heurystyczny

`score_formation` łączy:

- karę za odległość Manhattan od slotu,
- premię za ruch bez tackle zone (+1.5),
- kontekst piłki (press / zbliżenie do endzone).

Baseline wybiera formację z maksymalnym `h` (`pick_best_formation`).

### 5.3.3. Wybór z JEPA

`pick_best_formation_jepa` liczy parę `(h, j)` dla każdego kandydata. Tryby (`pick_mode`):

| Tryb | Opis |
|------|------|
| `tie_break` | Domyślny: max `h`; nadpisanie gdy `j_jepa > j_best + δ` w puli top-k |
| `blend` | `argmax(h + w · zscore(j))` |
| `jepa_max` | Jak tie_break, ale wybór z puli po `j` |

Normalizacja `zscore` stabilizuje skalę `j` między turami.

`queue_formation_moves` dodaje do kolejki akcji do `max_moves` ruchów `get_safest_path` (próg `min_path_prob`).

---

## 5.4. Agenci gry

### 5.4.1. `FormationBaselineBot`

Dziedziczy po `ScriptedBot` (mimicbot). W `_make_plan`:

1. Wywołanie pełnego planu scripted (bloki, podania, cage).
2. Jeśli plan kończy się `END_TURN` — wyczyszczenie i próba kroku formacji.
3. W przeciwnym razie wykonanie akcji scripted.

Plik: `agents/formation_baseline.py`.

### 5.4.2. `FormationJepaBot`

Nadpisuje `_formation_step` — zamiast `pick_best_formation` używa `pick_best_formation_jepa` z `JEPAFormationScorer`.

Parametry produkcyjne:

| Parametr | Wartość |
|----------|---------|
| `DELTA_OVERRIDE` | 0.020 |
| `TOP_K` | 3 |
| `PICK_MODE` | `tie_break` |
| `MAX_FORMATION_MOVES` | 1 |

Rejestracja: `FormationJepaBot.register_bot(checkpoint=...)` — pin domyślny z `BEST_CHECKPOINT` lub jawny `--checkpoint`.

### 5.4.3. `FormationJepaTourBot`

Wariant turniejowy z gate vs noop:

| Parametr | jepa | jepa-tour |
|----------|------|-----------|
| `GATE_DELTA` | — | 0.02 |
| `MIN_PATH_PROB` | 0.33 | 0.5 |
| `NOOP_GATE` | false | true |
| `OFFENSE_ONLY` | false | true |

Logika: formacja wykonana tylko gdy `score_delta(formacja) > score_delta(noop) + GATE_DELTA` i sytuacja pasuje (offense_only = tylko ofensywa).

Pin: `runs/eval/tour_gate_config.json`. Plik: `agents/formation_jepa_tour.py`.

### 5.4.4. `FormationJepaDrefBot`

Wariant eksperymentalny vs `drefsante`:

| Parametr | jepa | jepa-dref |
|----------|------|-----------|
| `PICK_MODE` | tie_break | blend |
| `BLEND_WEIGHT` | 0.75 | 2.0 |
| `TOP_K` | 3 | 6 |
| `MAX_FORMATION_MOVES` | 1 | 2 |
| `PROXY_STEPS` | 3 | 5 |
| Checkpoint | `CHECKPOINT_SCRIPTED` (główny wynik) | `BEST_CHECKPOINT` (fine-tune) |

Plik: `agents/formation_jepa_dref.py`.

### 5.4.5. Wizualizacja formacji hybrid (generated vs MimicBot)

Skrypt `scripts/export_hybrid_formation_examples.py` (cfg `exec_split_pick_jepa_max`) nagrywa snapy ofensywne, w których JEPA wybrało źródło `generated`, i zapisuje PNG z dwoma panelami: wybrany assignment oraz najlepszy szablon MimicBot oceniony tym samym scorerem JEPA. Katalog wszystkich serii: `runs/viz/README.md` (`scripts/aggregate_viz_indexes.py`). Foldery: `hybrid_generated_examples/`, `hybrid_dref_good/`, `hybrid_dref_questionable/` (`index.json`, `index.md`). Moduł rysunku: `mag_bb/viz/formation_plot.py`. Demo web (Bot Bowl UI): `scripts/serve_hybrid_demo.py`.

---

## 5.5. Scorer JEPA (`agents/jepa_scorer.py`)

### 5.5.1. Proxy stanu

Dla każdej formacji budowany jest **proxy** obserwacji spatial:

1. Kopia warstwy `OwnPlayerLayer`.
2. Pozycje zawodników przesunięte o `PROXY_STEPS` kroków `get_safest_path` w stronę slotów.
3. Wariant **noop**: pozycje bez zmiany.

### 5.5.2. `score_delta`

```
Δ = align(pred_z, obs_proxy_formacja) − align(pred_z, obs_proxy_noop)
```

- `pred_z` — predictor JEPA na bieżącym stanie (cache per tura),
- `align` — kombinacja cosinus similarity i ujemnego MSE w latent (`encode_target` bez gradientu).

Wysokie Δ oznacza, że model „widzi” lepszą przyszłość po ruchu formacji niż po bezczynności.

---

## 5.6. Model JEPA (`jepa/`)

### 5.6.1. Architektura

Wzorzec I-JEPA (`model.py`, `encoder.py`):

| Moduł | Wejście | Wyjście |
|-------|---------|---------|
| `StateEncoder` (context) | spatial (44×17×28), non_spatial (~115) | `z` ∈ ℝ²⁵⁶ |
| `StateEncoder` (target, EMA) | obs_{t+k} | `z_{t+k}` |
| `LatentPredictor` | `z_t` | `pred_z` |

Loss treningowy: `MSE(pred_z, z_{t+k})`. Target encoder aktualizowany EMA, bez gradientu.

### 5.6.2. Dataset

`JepaTransitionDataset` ładuje shardy `.pt` z polami par obserwacji dla horyzontów `k ∈ {1,…,5}`. Filtrowanie shardów z `random` w nazwie (`--exclude-random`), preferencja `drefsante` (`--prefer-substr`).

### 5.6.3. Nagrywanie

`recorder.py` opakowuje bota w `RecordingAgent` — obserwacja zapisywana w `act()` (kompatybilne z `fast_mode` botbowl). CLI: `scripts/record_jepa_data.py`.

### 5.6.4. Checkpointy

| Pin | Plik | Zastosowanie |
|-----|------|--------------|
| `CHECKPOINT_SCRIPTED` | `20260623_005541/best.pt` | Tabela główna vs scripted |
| `BEST_CHECKPOINT` | `20260623_073906/best.pt` | Fine-tune drefsante, bot `-dref` |

API: `resolve_jepa_checkpoint(pin="scripted"|"best")` w `jepa/checkpoint.py`.

---

## 5.7. Integracja z botbowl

### 5.7.1. Config turniejowy

`competition.py` — `BotBowlEnv` z `bot-bowl.json`, `competition_mode=True`, drużyna `human`.

### 5.7.2. Rejestr botów

`bots/registry.py` + `loaders.py` — lazy load MimicBot, drefsante (Java), rejestracja `formation-*` z checkpointiem.

### 5.7.3. Mecze i ewaluacja

`match.run_matchup` — naprzemienne role home/away, zbieranie W/D/L, TD, CAS.

| Skrypt | Rola |
|--------|------|
| `play_match.py` | Pojedyncza para botów |
| `eval_tournament.py` | **Turniej RR (metryka główna)** |
| `eval_jepa_report.py` | Raport pairwise (pomocniczy) |
| `eval_ablation.py` | Turniej round-robin (legacy) |
| `sweep_jepa_delta.py` | Dobór δ |
| `tune_vs_drefsante.py` | Grid parametrów `-dref` |
| `build_thesis_summary.py` | Manifest JSON |
| `export_thesis_tables.py` | Tabele LaTeX |
| `export_thesis_master_tex.py` | Szkielet rozdziału wyników |

---

## 5.8. Diagram klas (uproszczony)

```mermaid
classDiagram
    class ScriptedBot {
        +_make_plan()
        +act()
    }
    class FormationBaselineBot {
        +_formation_step()
    }
    class FormationJepaBot {
        +_formation_step()
        +DELTA_OVERRIDE
    }
    class FormationJepaDrefBot {
        +BLEND_WEIGHT
        +MAX_FORMATION_MOVES
    }
    class JEPAFormationScorer {
        +score_delta()
        +_predict_future()
    }
    class JEPAModel {
        +encode_context()
        +encode_target()
        +predict()
    }

    ScriptedBot <|-- FormationBaselineBot
    FormationBaselineBot <|-- FormationJepaBot
    FormationJepaBot <|-- FormationJepaDrefBot
    FormationJepaBot --> JEPAFormationScorer
    JEPAFormationScorer --> JEPAModel
```

---

## 5.9. Odtwarzalność (skrót)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_bots.py

# trening (opcjonalnie — checkpointy już w runs/jepa/)
python scripts/pipeline_jepa.py

# ewaluacja główna
python scripts/eval_jepa_report.py --games 20 --skip-drefsante `
  --checkpoint runs/jepa/20260623_005541/best.pt `
  --out runs/eval/thesis_report_retrain.json

# eksport tabel
python scripts/build_thesis_summary.py
python scripts/export_thesis_tables.py
python scripts/export_thesis_master_tex.py --full
```

---

## 5.10. Ograniczenia implementacyjne

1. **Proxy ruchu** modyfikuje tylko warstwę własnych zawodników — uproszczenie względem pełnej symulacji kroków.
2. **JEPA offline** — brak online learningu w trakcie meczu.
3. **drefsante** — osobny proces Java; wolna ewaluacja.
4. **Wariancja** — wyniki zależą od liczby meczy i seedów kości.

Szczegóły wyników: [WYNIKI.md](WYNIKI.md). Wnioski: [WNIOSKI.md](WNIOSKI.md).

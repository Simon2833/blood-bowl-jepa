# Operacje i wersjonowanie

> Chronologia eksperymentów: [KRONIKA.md](KRONIKA.md).  
> Wyniki: [WYNIKI.md](WYNIKI.md). Implementacja: [IMPLEMENTACJA.md](IMPLEMENTACJA.md), [JEPA.md](JEPA.md).

Ostatnia aktualizacja dokumentu: 2026-08-27. Tabele RR sprzed #76, także te przywołane poniżej, są nieważne (#76, #85). Czyste rankingi: #87 i #279 w [KRONIKA.md](KRONIKA.md).

**Repo GitHub (kod):** https://github.com/Simon2833/blood-bowl-jepa — bez `data/`, `runs/`, `.venv/`, JAR, wag `.pt` (zostają lokalnie na tej maszynie).

---

## 1. Agenci — role i co jest „produkcyjne”

| Bot | Rola w pracy | Checkpoint | Pin |
|-----|--------------|------------|-----|
| **formation-jepa** | **Agent główny** — wynik vs scripted (31:22 / 20 meczy) | v1 baseline | `runs/jepa/CHECKPOINT_SCRIPTED` |
| **formation-jepa-tour** | **Agent turniejowy** — gate vs noop, offense_only | v1 baseline | `runs/eval/tour_gate_config.json` |
| **formation-hybrid-jepa** | **Eksperyment** — unified pool (6 MB + generated) | v1 baseline | `runs/eval/hybrid_config.json` |
| **formation-jepa-dref** | **Eksperyment** pod drefsante (blend, więcej ruchów) | v1 dref | `runs/jepa/BEST_CHECKPOINT` |
| **formation-baseline** | Ablation bez JEPA (scripted + wybór formacji heurystyką) | — | — |
| scripted / drefsante | Boty referencyjne (MimicBot / Java) | — | — |

**Zasada:** nie nadpisuj v1 treningiem v2. Nowe eksperymenty → **jepav2** (`runs/jepa/v2/`).

**Parametry produkcyjne `formation-jepa`:** `pick_mode=tie_break`, `DELTA_OVERRIDE=0.020`, `top_k=3`, `proxy_steps=3`, `max_formation_moves=1`, `min_path_prob=0.33`.  
Hyperopt #29 (1456 cfg) **nie znalazł lepszej** konfiguracji na 20g — zostają domyślne.

Konfiguracja tuned `-dref` (seek faza 1, cfg 6): `runs/eval/dref_streak_config.json`  
→ `blend_weight=2.0`, `max_formation_moves=4`, `min_path_prob=0.18`, `top_k=6`, `proxy_steps=5`

---

## 2. Wersjonowanie checkpointów JEPA

```
runs/jepa/
├── v1/                          # ZAMROŻONE (formation-jepa + formation-jepa-dref)
│   ├── manifest.json
│   ├── baseline_jepa/best.pt    # → formation-jepa
│   ├── dref_jepa/best.pt        # → formation-jepa-dref
│   ├── PIN_BASELINE_JEPA
│   └── PIN_DREF_JEPA
├── v2/                          # Eksperymenty (gorsze w grze vs scripted niż v1)
│   ├── BEST_CHECKPOINT
│   └── <timestamp>/best.pt
├── CHECKPOINT_SCRIPTED          # → v1/baseline_jepa/best.pt
├── BEST_CHECKPOINT              # → v1/dref_jepa/best.pt
└── 20260623_*/                  # historyczne runy (archiwum)
```

| Wersja | Źródło oryginalne | Val loss (orient.) | vs scripted |
|--------|-------------------|--------------------|-------------|
| **v1 baseline** | `20260623_005541` | ≈0.110 | **31:22** (20g) — **kanon** |
| v1 dref | `20260623_073906` | ≈0.085 | słabszy vs scripted; ścieżka dref |
| v2 | `pipeline_jepav2` + search | **0.065** | 23:26 (20g) / search max ~19 pkt (12g) |

**Zamrożenie v1 (jednorazowo lub `--force`):**

```powershell
python scripts/freeze_jepa_v1.py
```

Kod: `src/mag_bb/jepa/versions.py`, `src/mag_bb/jepa/checkpoint.py` (piny `scripted`, `best`, `v2`).

---

## 3. Pipeline’y — który kiedy

| Skrypt | Cel | Uwagi |
|--------|-----|--------|
| `pipeline_jepa.py` | **Stary** — nagranie + trening z preferencją drefsante | Archiwum |
| **`pipeline_jepav2.py`** | freeze v1 → balanced record → train v2 → eval | Eksperymenty v2 (nie kanon) |
| `freeze_jepa_v1.py` | Kopiuje ckpt do `v1/`, aktualizuje piny | Bezpieczne bez `--force` |
| `record_jepa_data.py` | Shardy `*_vs_*.pt` w `data/jepa/transitions/` | |
| `train_jepa.py` | Trening SSL; `--balance-substrs`, `--pin` | |
| `selfplay_jepa_generations.py` | Pętla pokoleń JEPA: tour record → train → H2H vs prev | **Nie** nadpisuje `CHECKPOINT_SCRIPTED` |
| `stats_jepa_data.py` | Liczba shardów scripted/drefsante/random | |

### Pipeline v2 (pełny)

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/pipeline_jepav2.py
```

### Self-play pokoleń JEPA (#74)

```powershell
python scripts/selfplay_jepa_generations.py --generations 2 --games 20 --epochs 100
# kontynuacja (np. g03–g12):
python scripts/selfplay_jepa_generations.py --generations 10 --games 20 --epochs 100 --first-generation-index 3 --init-ckpt runs/jepa/selfplay/g01/train/20261029_214326/best.pt --prev-ckpt runs/jepa/v1/baseline_jepa/best.pt
```

Tour vs prev (albo vs siebie w g01). Promocja tylko gdy nowy ma więcej PktT na H2H. Pin `runs/jepa/selfplay/CHAMPION` — **nie** rusza `CHECKPOINT_SCRIPTED`. Shard ~1.2GB; bufor = hardlink. Po nagraniu `gXX/shards` są kasowane (zostają w buforze); `--keep-gen-shards` jeśli chcesz je trzymać.

Tylko trening na istniejących danych:

```powershell
python scripts/pipeline_jepav2.py --skip-freeze --skip-record
```

### Balans shardów

- `scripted_vs_scripted` — mecze scripted/scripted  
- `drefsante` — mecze scripted/drefsante  

Flaga: `--balance-substrs scripted_vs_scripted,drefsante`  
Implementacja: `select_balanced_shards()` w `src/mag_bb/jepa/dataset.py`

---

## 4. Ewaluacja — skrypty i raporty

| Skrypt | Co robi | Główny output |
|--------|---------|---------------|
| `eval_jepa_report.py` | Pairwise (jepa, baseline) vs scripted/drefsante | `thesis_report_retrain.json` |
| `eval_ablation.py` | Turniej RR | `ablation_*.json` |
| `eval_dref_report.py` | jepa-dref vs drefsante | `dref_vs_drefsante.json` |
| `sweep_jepa_delta.py` | Dobór δ | `delta_sweep_*.json` |
| `seek_dref_streak.py` | Szukaj 3W z rzędu vs drefsante | `dref_streak_*.json` |
| **`hyperopt_jepa_agent.py`** | Grid parametrów agenta (bez retrain, 1456 cfg) | `hyperopt_jepa_agent.json` |
| `hyperopt_tournament.py` | RR: default + top-3 hyperopt | `hyperopt_tournament.json` |
| **`eval_tournament.py`** | **Kanon RR** (PktT + SumTD) | `tournament_v1*.json` |
| **`tune_tour_gate.py`** | Grid gate/path dla tour | `tune_tour_gate.json` |
| **`tune_tour_situational.py`** | Screen offense_only / BC / higher_gate | `tune_tour_situational.json` |
| **`tune_tour_nudges.py`** | A/B lokalne nudges szablonów | `tune_tour_nudges.json` |
| **`eval_formation_gen.py`** | gen / gen-jepa vs scripted + log filtrów | `formation_gen_*.json` |
| **`eval_hybrid.py`** | RR screening hybrid vs tour/jepa (+ diagnostyka źródeł) | `hybrid_screen_*.json` |
| **`eval_hybrid_ab.py`** | A/B: conservative / hybrid / hybrid-template vs tour, dref, scripted | `hybrid_ab_*.json` |
| **`tune_hybrid_gate.py`** | Grid + `--variants` gate/path/noop/tpl dla hybrid | `tune_hybrid_gate*.json` |
| **`tune_hybrid_sweep.py`** | Hybrid v2: top_k, pick_mode, exec_path, 10 cfg × RR 8g + drefsante | `tune_hybrid_sweep_8g.json` |
| **`eval_hybrid_confirm.py`** | Confirm cfg z sweepu v2 — duży RR (40–50g) + drefsante | `hybrid_confirm_*.json` |
| `tune_vs_drefsante.py` | Sweep wariantów vs drefsante | `tune_drefsante_*.json` |
| `compare_jepa_ckpts.py` | Pairwise v1 vs v2 | `ckpt_compare_*.json` |
| `build_thesis_summary.py` | Manifest JSON + tabele | `thesis_summary.json` |
| `export_thesis_tables.py` | LaTeX z raportów | `runs/eval/*.tex` |

**Ważne raporty (nie kasować):**

| Plik | Opis |
|------|------|
| `thesis_report_retrain.json` | Wynik **pomocniczy** pairwise: jepa 31 vs scripted 22 (20 meczy) |
| `ablation_final.json` | Mini-turniej 4 boty, 4 mecze/para |
| `ablation_big_tuned.json` | Historyczny duży turniej (#23): scripted 65 … jepa 31 |
| **`tournament_v1.json`** | **#40 metryka główna:** tour **57**, jepa 50, baseline 45, dref 44, scripted 28 |
| **`tour_vs_drefsante_20g.json`** | #41 tour vs drefsante 20g: **30:30** (10-0-10) |
| **`tour_vs_drefsante_50g.json`** | #42 tour vs drefsante 50g: **71:71** (21-8-21) |
| **`tune_tour_gate.json`** | #43 grid gate×path; best **0.01 / 0.7** (screen 4g, odrzucony) |
| **`tune_tour_situational.json`** | #46 situational screen 8g; best **offense_only** |
| **`tour_gate_config.json`** | Pin: **0.02/0.5 + offense_only** (#47) |
| **`tournament_v1_20g.json`** | #44 RR 20g (pin screen): baseline **128**, tour **110** |
| **`tournament_v1_20g_pin40.json`** | #45 RR 20g (0.02/0.5): jepa **135**, tour **124** |
| **`tune_tour_nudges.json`** | #48 nudges A/B: **regresja** (43/#4 vs 56/#1) |
| **`tournament_v1_20g_situational.json`** | #47 RR 20g (offense_only): jepa **137**, tour **128** |
| `dref_vs_drefsante.json` | jepa-dref 12 meczy vs drefsante |
| `dref_streak_search.json` | Seek 3W — max_streak=2 |
| **`hyperopt_jepa_agent.json`** | Hyperopt #29 — best confirm 26:26; brak lepszy niż 31:22 |
| **`formation_gen_smoke.json`** | #31 gen v1: 8g gen 8:11, gen-jepa 5:17 |
| **`formation_gen_v2.json`** | #32 gen v2 8g: gen **16:4**, gen-jepa 10:13, baseline 12:9 |
| **`formation_gen_v2_20g.json`** | #33 confirm 20g: gen **13:37**, gen-jepa **17:35** |
| **`formation_gen_v3_8g.json`** | #34 v3 8g: gen **2:20**, gen-jepa **8:14** (overrides 52) |
| **`formation_gen_v3_20g.json`** | #35 v3 20g: gen **14:38**, gen-jepa **16:37** (overrides 122) |
| **`formation_gen_v4_8g.json`** | #36 v4 8g: gen **6:12**, gen-jepa **5:14** |
| **`formation_gen_v4_20g.json`** | #37 v4 20g: gen **12:42**, gen-jepa **22:31** |
| **`formation_gen_v5_b_8g.json`** | #38 tryb B 8g: gen 7:13, gen-jepa 9:12 |
| **`formation_gen_v5_b_20g.json`** | #39 tryb B 20g: gen **30:24** (≈scripted skips), gen-jepa **13:40** |
| **`hybrid_config.json`** | Pin hybrid: gate=0.02, path=0.5, offense_only, top_k=8 (#49) |
| **`hybrid_smoke_test.json`** | #50 RR 2g: hybrid #3 (smoke) |
| **`hybrid_screen_8g.json`** | #51 RR 8g: hybrid **#1 PktT 47**; moves=0, gate_skip 100% |
| **`hybrid_screen_20g.json`** | #52 RR 20g + drefsante: hybrid **#1 PktT 171**, dref #2 156; moves=0 |
| **`hybrid_ab_8g.json`** | #53 A/B 8g: tour #1 65, conservative #2 61, template #3 60; skip-residual potwierdzone |
| **`tune_hybrid_gate.json`** | #54 grid 12 cfg: **0/12 moves>0** |
| **`tune_hybrid_gate_variants.json`** | #55 warianty 8 cfg: **0/8 moves>0** (bug pin — naprawiony #56) |
| **`tune_hybrid_sweep_8g.json`** | #56 sweep v2 10 cfg × 8g: **8/10 moves>0**; best **gate_neg05 80 moves** |
| **`hybrid_confirm_gate_neg05_50g.json`** | #57 confirm 50g: hybrid **#2 PktT 298**, tour #3 295, dref #1 313; **602 moves** |
| `thesis_summary.json` | Agregat pod LaTeX |

### Hybrid confirm (#57)

```powershell
python scripts/eval_hybrid_confirm.py --cfg gate_neg05 --games 50 --quiet --out runs/eval/hybrid_confirm_gate_neg05_50g.json
```

### Hybrid sweep v2 (#56)

```powershell
python scripts/tune_hybrid_sweep.py --games 8 --quiet --out runs/eval/tune_hybrid_sweep_8g.json
# podzbiór wariantów / wznowienie (zapis częściowy w --out):
python scripts/tune_hybrid_sweep.py --games 8 --quiet --variants gate_neg05 force_noop_off
```

Nowe parametry agenta: `EXEC_PATH_PROB`, `EXEC_FAILS`, `GATE_DELTA_TEMPLATE/GENERATED`, `TEMPLATE_BIAS`. Pin `hybrid_config.json` musi być zsynchronizowany — `make_bot()` ładuje go przy każdym meczu.

### Hyperopt agenta (#29)

```powershell
python scripts/hyperopt_jepa_agent.py --phase all --games 8 --confirm-top 15 --confirm-games 20 --quiet
# wznowienie:
python scripts/hyperopt_jepa_agent.py --resume --quiet
```

- Sweep: 1456 konfiguracji × 8 meczy vs scripted (ten sam ckpt v1).  
- Confirm: top 15 × 20 meczy.  
- Best sweep: 22:1 (`tie_break`, δ=0.03, proxy=4, top_k=2) — **nie trzyma się** na 20g (23:29).  
- Best confirm: **26:26** (`jepa_max`, δ=0.01, proxy=4, top_k=3).  
- **Wniosek:** zostajemy przy domyślnych δ=0.020 / tie_break.

### Turniej duży (2026-06-23)

5 botów, 8 meczy/para: scripted **65** pkt, drefsante 53, **jepa-dref 44**, jepa 31, baseline 27.  
→ `runs/eval/ablation_big_tuned.json`

---

## 5. Porównanie jepa vs jepa-dref (skrót)

| Para | formation-jepa | formation-jepa-dref |
|------|----------------|---------------------|
| vs scripted (główna próba) | **31:22** (20 meczy) | 5:17 (8 meczy, turniej) |
| vs drefsante | 0:12 (4 mecze) / 10:13 (8 meczy) | 2:32 (12 meczy) / **8:14** (8 meczy) |
| Turniej RR (duży) | 31 pkt (#4) | **44 pkt (#3)** |

**Wniosek dokumentacyjny:** `formation-jepa` = wkład pracy vs scripted; `formation-jepa-dref` = eksperyment vs drefsante.

---

## 6. Pułapki / doświadczenia

1. **MSE val loss ≠ siła gry** — fine-tune drefsante i v2 obniżają loss, nie poprawiają vs scripted.
2. **drefsante wolny (Java)** — ewaluacje w tle, `--quiet`.
3. **Nie uruchamiaj 2× `seek_dref_streak` / `hyperopt_jepa_agent`** — locki w `runs/eval/`.
4. **Sweep / screen na małej próbie jest mylący** — 4g (#43) i 8g (gen) bywają optymistyczne; confirm na 20g przed zmianą pinu.
5. **Nie commituj** `data/jepa/`, dużych `.pt`, `runs/` — tylko kod/docs (patrz `.gitignore`).
6. Unicode w printach Windows (cp1250) — unikaj strzałek/`δ` w `print()` (ascii / `delta=`).

---

## 7. Stan projektu

1. Tuning tour (#40–#48): pin **offense_only**; lokalne nudges odrzucone.  
2. Hybrid formations (#49–#57): gate_neg05 confirm **50g** — hybrid **#2 PktT 298**, 602 ruchów; tour #3; drefsante #1.  
3. Metryka główna: turniej RR; `formation-jepa-tour` zwykle #1–#2; H2H vs drefsante ≈ remis.  
4. Dalsze prace: dokumentacja / tekst pracy; ewentualny retrain JEPA jako osobna ścieżka.

---

## 8. Mapa dokumentów

| Plik | Zawartość |
|------|-----------|
| [KRONIKA.md](KRONIKA.md) | **Chronologia testów** (co, kiedy, w jakiej kolejności) |
| [PRACA.md](PRACA.md) | Mapa rozdziałów + artefakty |
| [OPERACJE.md](OPERACJE.md) | Jak uruchomić skrypty, wersje, piny |
| [ANALIZA_RESIDUAL_DREFSANTE.md](ANALIZA_RESIDUAL_DREFSANTE.md) | Residual moves + dlaczego tour bije drefsante w RR |
| [WYNIKI.md](WYNIKI.md) | Rozdział wyników (tabele, wnioski) |
| [METODOLOGIA.md](METODOLOGIA.md) | Protokół eksperymentów |
| [IMPLEMENTACJA.md](IMPLEMENTACJA.md) | Moduły kodu, diagramy |
| [JEPA.md](JEPA.md) | Plan techniczny JEPA |
| [BOTS.md](BOTS.md) | Boty referencyjne i nasze |
| [PROJEKT.md](../PROJEKT.md) | Skrót stanu projektu |
| [README.md](../README.md) | Setup + klon z GitHub |

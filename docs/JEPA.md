# JEPA + formacje — plan implementacji

Podejście: **decyzja przez formacje** + **JEPA** jako model świata w przestrzeni latent.

Powiązane: [OPERACJE.md](OPERACJE.md) (**wersje, pipeline, raporty**), [PROJEKT.md](../PROJEKT.md), [BOTS.md](BOTS.md), [METODOLOGIA.md](METODOLOGIA.md), [IMPLEMENTACJA.md](IMPLEMENTACJA.md), [WYNIKI.md](WYNIKI.md), [WNIOSKI.md](WNIOSKI.md).

---

## Wersjonowanie checkpointów (v1 / v2)

| Wersja | Agent | Ścieżka | Pin |
|--------|-------|---------|-----|
| **v1 baseline** | `formation-jepa` | `runs/jepa/v1/baseline_jepa/best.pt` | `CHECKPOINT_SCRIPTED` |
| **v1 dref** | `formation-jepa-dref` | `runs/jepa/v1/dref_jepa/best.pt` | `BEST_CHECKPOINT` |
| **v2** | eksperymenty (#25–28) | `runs/jepa/v2/<timestamp>/` | `v2/BEST_CHECKPOINT` |

- Zamrożenie v1: `python scripts/freeze_jepa_v1.py`
- Trening v2: `python scripts/pipeline_jepav2.py` (nie nadpisuje v1; **gorszy w grze** niż v1)
- Hyperopt parametrów agenta (bez retrain): `python scripts/hyperopt_jepa_agent.py` — **nie pobił 31:22**
- Kod: `src/mag_bb/jepa/versions.py`, `select_balanced_shards()` w `dataset.py`

Szczegóły: **[OPERACJE.md](OPERACJE.md)** · chronologia: **[KRONIKA.md](KRONIKA.md)**.

---

## Architektura docelowa

```
Mecze botów → pary (obs_t, obs_{t+k})
                    ↓
              JEPA (encoder + predictor w latent)
                    ↓
Kandydaci formacji → ocena w latent („czy ta formacja prowadzi do dobrego stanu?”)
                    ↓
              Wykonanie legalnych akcji w botbowl
```

JEPA **nie wybiera akcji bezpośrednio** z 8117 możliwości. Daje reprezentację przyszłości; wybór nadal przez **formacje + scorer**.

Obserwacje botbowl (Bot Bowl V):

| Pole | Kształt (orientacyjnie) |
|------|-------------------------|
| `spatial_obs` | `(44, 17, 28)` |
| `non_spatial_obs` | ~115–116 floatów |
| `action_mask` | opcjonalnie przy agencie |

---

## Etap 1 — Pipeline danych

**Cel:** pary `(obs_t, obs_{t+k})` z meczów na configu **Bot Bowl V** (`bot-bowl.json`, `competition_mode=True`).

**Źródła:**

- **nagranie live (zaimplementowane):** `scripts/record_jepa_data.py` — `BotBowlEnv.get_state()` co krok w trakcie meczu botów
- replay `.rep` w `data/botbowl-replays/` — kroki to JSON (`game.to_json()`), brak `Game.from_json` w botbowl; ekstrakcja obs wymagałaby własnego deserializera — na razie **nie używane**

**Parametry:**

- `k` = 1…5 kroków (I-JEPA: przewiduj latent **odległego** stanu, nie następnej akcji)
- boty jako źródło: `scripted`, `drefsante`, później własny agent
- zapis: `data/jepa/` (np. shardy `.pt` lub HDF5)

**Milestone:** `scripts/record_jepa_data.py` + `src/mag_bb/jepa/dataset.py`, ≥50 meczy, loader zwraca `(spatial_t, non_spatial_t, spatial_{t+k}, non_spatial_{t+k})`.

```bash
python scripts/record_jepa_data.py scripted scripted --games 50 --verify
python scripts/train_jepa.py --data data/jepa/transitions --epochs 30
# logi co ~20–30 s: --heartbeat-sec 15 / --log-every-sec 20
```

**Uwaga techniczna:** replay `.rep` przechowuje `game.to_json()` bez deserializera w botbowl. Nagrywanie live opakowuje boty w `RecordingAgent` — obserwacje zbierane w `act()` (tak jak mimicbot IL), bo przy `fast_mode` mecz często kończy się wewnątrz `init()`.

---

## Etap 2 — Minimalny JEPA (self-supervised)

Na wzór [I-JEPA](https://arxiv.org/abs/2301.08243):

| Moduł | Rola |
|-------|------|
| **Context encoder** | CNN(spatial) + MLP(non_spatial) → wektor `z` |
| **Target encoder** | ta sama architektura, EMA / stop-grad na `obs_{t+k}` |
| **Predictor** | `z_t → pred_z`, loss = `‖pred_z − z_{t+k}‖²` w latent |

Bez nagród, bez heada akcji — czysty world model.

**Pliki (plan):**

```
src/mag_bb/jepa/
  dataset.py
  encoder.py
  model.py
scripts/train_jepa.py
```

**Milestone:** loss spada na train/val; checkpoint `runs/jepa/...`.

```bash
python scripts/train_jepa.py --data data/jepa/transitions --epochs 30
python scripts/train_jepa.py --data data/jepa/transitions --epochs 30 --patience 5 --min-delta 1e-4
python scripts/train_jepa.py --data data/jepa/transitions --epochs 5 --batch-size 64  # szybki test
```

**Milestone:** bot `formation-baseline` w `play_match` / `round_robin.py`.

```bash
python scripts/play_match.py formation-baseline scripted --games 2
python scripts/play_match.py formation-baseline scripted --games 2
```

---

## Etap 3 — Formacje (agent bez JEPA = baseline)

**Reprezentacja formacji:** współrzędne własnych 11 pionków `(x, y)`.

**Pętla decyzyjna:**

1. Wygeneruj X kandydatów (warianty Wedge/Zone, perturbacje, heurystyki).
2. Oceń każdego **heurystycznym scorerem** (bez JEPA).
3. Wybierz najlepszą formację.
4. Wykonaj kolejną legalną akcję zbliżającą do formacji (`Agent.act`).

Wzorzec bliski **GrodBot / scripted**: wiele planów → score → wybór → krok.

**Milestone:** bot `formation-baseline` rejestrowany w botbowl, mecze vs `scripted` i boty referencyjne.

---

## Etap 4 — Agent z JEPA + ewaluacja

Podmiana scorer w kroku 2:

- **delta JEPA**: `score_delta = align(pred, proxy_formacji) − align(pred, bez_ruchu)`
- proxy: 3 kroki `get_safest_path` w stronę slotów (horyzont treningu k=1..5)
- wybór: domyślnie **ta sama formacja co baseline**; JEPA przełącza gdy `delta_jepa > delta_baseline + 0.020` w top-3 heurystyki
- po formacji: pełny `scripted` najpierw; formacja tylko gdy scripted kończy turę

**Retrening modelu** (~6–8 h na CPU, domyślne limity w `train_jepa.py`):

```powershell
python scripts/record_jepa_data.py scripted scripted --games 50
python scripts/record_jepa_data.py scripted drefsante --games 30
python scripts/train_jepa.py --data data/jepa/transitions --exclude-random
```

Domyślnie: 30 shardów, **12k próbek train + 2k val** (fp16 w RAM), 15+5 batchy/epokę, ~2–3 min/epoka na CPU.

**Dane (2026-06):** ~188 shardów (`scripted` 100, `drefsante` 60, `random` 28) — `python scripts/stats_jepa_data.py`.

**Retrening z naciskiem na drefsante:**

```powershell
python scripts/pipeline_jepa.py --record-drefsante 20 --epochs 30
# lub ręcznie:
python scripts/train_jepa.py --data data/jepa/transitions --exclude-random --prefer-substr drefsante --max-shards 40
```

`--prefer-substr drefsante` — przy limicie shardów najpierw bierze mecze vs drefsante.

**Wyniki historyczne (`thesis_report.json`, delta=0.010, 12 meczy):** JEPA wyglądał lepiej od scripted — przy większej próbie (20 meczy) wynik się wyrównał; po sweepie ustawiono **delta=0.020**.

| Agent | vs | W-D-L | Pkt | TD |
|-------|-----|-------|-----|-----|
| formation-jepa | scripted | 6-4-2 | 22 | 1.2:0.5 |
| formation-baseline | scripted | 3-5-4 | 14 | 0.8:1.0 |

**Tuning delta** (`delta_sweep_20260623_002617.json`, 12 meczy vs scripted): najlepszy `0.020` (7-1-4, 22 pkt); `0.010` słabszy (2-4-6, 10 pkt). Wyższy próg = rzadsze nadpisywanie heurystyki.

**Eksport LaTeX:** `python scripts/export_thesis_tables.py` → `runs/eval/*.tex` (wymaga `\usepackage{booktabs}`).

**Szkic rozdziału wyników:** [WYNIKI.md](WYNIKI.md) — gotowy tekst + odwołania do tabel.

```bash
python scripts/eval_jepa_report.py --games 12 --drefsante-games 4
python scripts/sweep_jepa_delta.py --games 12 --opponent scripted
python scripts/plot_jepa.py
```

## Etap 5 — Ewaluacja i raporty

```bash
python scripts/eval_jepa_report.py --games 12
python scripts/eval_ablation.py --games 4
python scripts/plot_jepa.py
```

Boty domyślne: baseline, jepa, scripted, drefsante (bez `random` / `mimicbot`).

Wyniki JSON: `runs/eval/ablation_<timestamp>.json` — ranking + wyniki każdej pary.

Wykres treningu: `runs/jepa/<run>/loss.png`.

**Ablation pod pracę:**

| Wariant | Co testuje |
|---------|------------|
| `formation-baseline` | formacje + heurystyka |
| `formation-jepa` | czy JEPA poprawia wybór formacji |
| `scripted` / `drefsante` | boty referencyjne |

Metryki: W/D/L, `td_diff`, casualties (Bot Bowl V).

**Wyniki (2026-06):** checkpoint `runs/jepa/*/best.pt`, `DELTA_OVERRIDE=0.020` (sweep 12 meczy vs scripted: najlepszy przy 0.020, 22 pkt).

| Raport | Mecze | Kluczowy wynik |
|--------|-------|----------------|
| `thesis_report_retrain.json` | 20 | JEPA > scripted (31 vs 22 pkt), checkpoint `20260623_005541` |
| `thesis_report.json` | 12 (+4 drefsante) | historyczny, delta=0.010 |

Pełne tabele: [PROJEKT.md](../PROJEKT.md).

---

## Etapy pipeline (orientacyjnie)

| # | Etap | Uwagi |
|---|------|-------|
| 1 | Nagranie transitions / replay | drefsante jest wolniejszy |
| 2 | Dataset loader `(t, t+k)` | |
| 3 | Encoder + predictor, trening SSL | |
| 4 | Agent formacji + heurystyka (baseline) | równolegle z 2–3 |
| 5 | JEPA w scorerze + ewaluacja | po działającym modelu |

Główna ścieżka pracy to formacje + JEPA; pełne PPO/A2C na przestrzeni ~8000 akcji nie jest celem tego projektu.

---

## Co już mamy vs czego brakuje

| Zasób | Gdzie | Nadaje się do JEPA? |
|-------|-------|---------------------|
| `scripted_dataset/*.pt` (~12k) | mimicbot-src | **Częściowo** — tylko `(obs, akcja)`, brak `t+k`, inny config |
| Replay `.rep` | `data/botbowl-replays/bot-bowl-v/` (100 meczy) | **Tak** — gotowe |
| FUMBBL JSON | mimicbot-src/fumbbl_data | **Opcjonalnie** — ludzkie gry, inny format, trzeba konwersji |
| Replay Bot Bowl V | Google Drive (botbowl docs) | **Tak** — zewnętrzne, do importu |

Inne boty uczą się **inaczej**: mimicbot = IL na akcjach scripted; drefsante/scripted = reguły/Java, bez datasetu ML.

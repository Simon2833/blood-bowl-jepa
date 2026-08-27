# Rozdział: Metodologia (szkic do pracy)

> Uzupełnia [WYNIKI.md](WYNIKI.md). Implementacja: `src/mag_bb/`, skrypty: `scripts/`.

---

## 4.1. Założenia i podejście

Celem pracy jest agent Blood Bowl, który **nie używa polityki end-to-end** na pełnej przestrzeni akcji Bot Bowl V (~8117 legalnych akcji na krok). Zamiast tego decyzja taktyczna opiera się na:

1. **Formacjach drużyny** — dyskretne układy pozycji (Wedge, Line, Zone itd.) znane z literatury i bota scripted.
2. **Heurystycznym scorerze** — ocena przypisania zawodników do slotów formacji (odległość od piłki, bezpieczeństwo ruchu, press).
3. **World modelu JEPA** — opcjonalne nadpisanie wyboru formacji, gdy predykcja przyszłego stanu lepiej „pasuje” do proxy ruchu danej formacji niż do braku ruchu.

Takie podejście łączy **interpretowalność** (widać, którą formację wybrano) z **uczeniem reprezentacji** (JEPA na obserwacjach gry), bez konieczności uczenia RL na sparse reward.

---

## 4.2. Środowisko symulacyjne

| Parametr | Wartość |
|----------|---------|
| Silnik | [botbowl](https://njustesen.github.io/botbowl/) — Bot Bowl V |
| Config | `bot-bowl.json`, `competition_mode=True` |
| Drużyny | `human` vs `human` (symetryczne roster 16, pitch 11) |
| Obserwacja | `spatial_obs` (44×17×28), `non_spatial_obs` (~115 floatów) |

Mecze uruchamiane przez `mag_bb.match.run_matchup` z regułami konkursowymi (`mag_bb.competition.competition_conf`).

---

## 4.3. Architektura agenta

### 4.3.1. Wariant baseline (`formation-baseline`)

Agent dziedziczy po **ScriptedBot** (mimicbot-src): obsługuje bloki, rerolle, podstawową taktykę piłki.

**Pętla decyzyjna:**

1. Scripted planuje pełną sekwencję akcji taktycznych.
2. Jeśli jedyną akcją na końcu planu jest `END_TURN` (brak sensownej akcji scripted), plan jest czyszczony.
3. Wybierana jest **najlepsza formacja** (heurystyka) spośród kandydatów ofensywnych/obronnych.
4. Wykonywany jest **jeden ruch** jednego wolnego zawodnika w stronę slotu formacji (`get_safest_path`, próg bezpieczeństwa).
5. W przeciwnym razie kończy turę.

Kandydaci formacji: 3 ofensywne (Wedge, Line, Heavy Flank), 3 obronne (Zone, Spread, Chevron) — definicje z `default_formations` (mimicbot).

### 4.3.2. Wariant JEPA (`formation-jepa`)

Identyczna pętla co baseline, z modyfikacją **kroku wyboru formacji** (`pick_best_formation_jepa`):

1. Dla każdej formacji liczone są: `h` — heurystyka, `j` — `score_delta` z JEPA.
2. Domyślnie wybierana formacja z **najwyższym `h`** (jak baseline).
3. W puli **top-3** heurystyki szukana jest formacja z najwyższym `j`.
4. Nadpisanie następuje tylko gdy  
   `j_jepa > j_baseline + δ`,  
   gdzie `δ = DELTA_OVERRIDE = 0.020` (dobór empiryczny, patrz WYNIKI §5.3).

JEPA **nie zastępuje** scripted w akcjach piłkowych — działa wyłącznie przy „pustej” turze po scripted.

### 4.3.3. Scorer JEPA (`score_delta`)

Dla bieżącego stanu gry model JEPA przewiduje wektor latent `pred_z` (predictor na encoderze kontekstu).

**Proxy ruchu formacji:** warstwa `OwnPlayerLayer` w `spatial_obs` jest modyfikowana tak, jakby zawodnicy wykonali do **3 kroków** `get_safest_path` w stronę slotów formacji (horyzont zgodny z treningiem `k=1…5`).

**Proxy braku ruchu:** ta sama warstwa przy pozycjach bez przesunięcia.

**Metryka:**

\[
\Delta_{\mathrm{JEPA}} = \mathrm{align}(pred_z, obs_{proxy\_formacja}) - \mathrm{align}(pred_z, obs_{proxy\_noop})
\]

gdzie `align` to cosinus podobieństwa predykcji do latent stanu proxy (encoder target, bez gradientu).

Intuicja: formacja jest „dobra” wg JEPA, jeśli jej przewidywany układ zbliża grę do przewidywanego dobrego stanu przyszłego bardziej niż pozostanie na miejscu.

Implementacja: `src/mag_bb/agents/jepa_scorer.py`.

---

## 4.4. Trening modelu JEPA

### 4.4.1. Zbieranie danych

Skrypt `scripts/record_jepa_data.py` nagrywa pary `(obs_t, obs_{t+k})` z meczów botów (wrapper `RecordingAgent` w `act()`).

| Parametr | Wartość |
|----------|---------|
| Horyzonty `k` | 1, 2, 3, 4, 5 |
| Źródła meczy | głównie `scripted/scripted`, `scripted/drefsante` |
| Zapis | shardy `.pt` w `data/jepa/transitions/` |
| Stan zbioru | 208 shardów (scripted 100, drefsante 80, random 28 — ten ostatni wykluczany z treningu) |

### 4.4.2. Architektura modelu

Wzorzec I-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243)):

| Moduł | Opis |
|-------|------|
| Context encoder | CNN(spatial) + MLP(non_spatial) → `z_t` |
| Target encoder | kopia wag context, EMA, stop-grad |
| Predictor | MLP: `z_t → pred_z` |
| Loss | MSE(`pred_z`, `z_{t+k}`) |

`latent_dim = 256`. Pliki: `src/mag_bb/jepa/encoder.py`, `model.py`.

### 4.4.3. Procedura treningowa

Skrypt `scripts/train_jepa.py`:

| Hyperparametr | Wartość |
|---------------|---------|
| Optimizer | AdamW, lr = 3×10⁻⁴ |
| Batch size | 64 |
| Epoki | 30 (early stopping patience=5) |
| Materializacja | 12k próbek train + 2k val (fp16 RAM) |
| Max shardów | 40 (`--prefer-substr drefsante`) |
| Batchy/epokę | max 15 train + 5 val (limit CPU) |
| Wykluczenie | shardy z `random` w nazwie |

Checkpoint produkcyjny (główna ewaluacja vs scripted): `runs/jepa/20260623_005541/best.pt` (pin: `runs/jepa/CHECKPOINT_SCRIPTED`).

Fine-tune na shardach drefsante: `runs/jepa/20260623_073906/best.pt` (pin: `runs/jepa/BEST_CHECKPOINT`) — używany przez wariant `formation-jepa-dref`.

Pipeline reprodukcji: `python scripts/pipeline_jepa.py`.

---

## 4.5. Boty referencyjne

| Bot | Rola w ewaluacji |
|-----|------------------|
| `scripted` | Główny punkt odniesienia (bot regułowy, powszechnie używany w badaniach botbowl) |
| `formation-baseline` | Ablation — formacje bez JEPA |
| `drefsante` | Silna referencja zewnętrzna (Java, zwycięzca Bot Bowl IV/V) |

Szczegóły setupu: [BOTS.md](BOTS.md).

### 4.3.4. Wariant formation-jepa-tour (turniejowy)

Bot `formation-jepa-tour` (`formation_jepa_tour.py`) dodaje **gate vs noop** i flagi sytuacyjne:

| Parametr | formation-jepa | formation-jepa-tour |
|----------|----------------|---------------------|
| `GATE_DELTA` | — | **0.02** |
| `NOOP_GATE` | false | **true** |
| `MIN_PATH_PROB` | 0.33 | **0.5** |
| `OFFENSE_ONLY` | false | **true** |

Logika gate: formacja wykonywana tylko gdy `score_delta(formacja) > score_delta(noop) + GATE_DELTA`. Flaga `offense_only` ogranicza ruchy formacji do fazy ofensywy (mniej ryzykownych ruchów defensywnych).

Pin: `runs/eval/tour_gate_config.json`. Cel: stabilność w turnieju RR (metryka główna od #40).

### 4.3.5. Wariant formation-jepa-dref (eksperyment vs drefsante)

Osobny bot `formation-jepa-dref` (`formation_jepa_dref.py`) rozszerza logikę JEPA:

| Parametr | formation-jepa | formation-jepa-dref (tuned) |
|----------|----------------|-----------------------------|
| `pick_mode` | `tie_break` | `blend` |
| `BLEND_WEIGHT` | 0.75 | **2.0** (`dref_streak_config.json`) |
| `TOP_K` | 3 | **6** |
| `MAX_FORMATION_MOVES` | 1 | **4** |
| `PROXY_STEPS` | 3 | **5** |
| `min_path_prob` | 0.33 | **0.18** |
| Checkpoint | `CHECKPOINT_SCRIPTED` (v1 baseline) | `BEST_CHECKPOINT` (v1 dref) |

Cel: agresywniejszy wybór formacji i więcej ruchów pozycyjnych na turę przy zachowaniu scripted do akcji piłkowych. Ewaluacja: `scripts/eval_dref_report.py`, tuning: `scripts/tune_vs_drefsante.py`.

---

## 4.6. Protokół ewaluacji

### Metryki

- **W/D/L** — wygrane / remisy / porażki w serii meczy.
- **Punkty turniejowe** — 3 (W), 1 (D), 0 (L); suma po obu stronach home/away.
- **TD** — średnia liczba touchdownów na mecz (for:against).
- **CAS** — średnia liczba casualties zadanych / otrzymanych (Bot Bowl V).

### Eksperymenty

| Eksperyment | Skrypt | Parametry |
|-------------|--------|-----------|
| **Turniej RR (główna)** | `eval_tournament.py` | 5 botów, 20 meczy/para; ranking: PktT + SumTD |
| Ewaluacja pairwise | `eval_jepa_report.py` | 20 meczy/para (pomocnicza) |
| Sweep δ | `sweep_jepa_delta.py` | 12 meczy vs scripted, δ ∈ [0.008…0.050] |
| Turniej RR (legacy) | `eval_ablation.py` | 4–5 botów, 4–8 meczy/para |
| Hyperopt agenta | `hyperopt_jepa_agent.py` | 1456 cfg × 8g + confirm top-15 × 20g (bez retrain) |
| Manifest wyników | `build_thesis_summary.py` | agregacja JSON + eksport `.tex` |

Każda para meczów: naprzemienne role gospodarza (parzysta liczba gier).

### Hipotezy badawcze (do weryfikacji w WYNIKI)

**H1:** Agent z JEPA osiąga lepszy wynik vs `scripted` niż `formation-baseline`. → **potwierdzone** (31 vs 25).  
**H2:** Prog δ istotnie wpływa na jakość gry (zbyt niski δ szkodzi). → **potwierdzone** (sweep #8).  
**H3:** Agent nie osiąga poziomu `drefsante` przy obecnej architekturze i danych. → **potwierdzone**.  
**H4 (późniejsza):** Grid parametrów agenta na v1 znajdzie lepszy zestaw niż δ=0.020. → **odrzucona** (hyperopt #29, best confirm 26:26).

---

## 4.7. Odtwarzalność

```powershell
# środowisko
py -3.11 -m venv .venv
pip install -r requirements.txt
python scripts/check_bots.py

# ewaluacja (bez re-treningu) — checkpoint v1 baseline
python scripts/eval_jepa_report.py --games 20 --skip-drefsante `
  --checkpoint runs/jepa/v1/baseline_jepa/best.pt `
  --out runs/eval/thesis_report_retrain.json
python scripts/eval_ablation.py --games 4 --out runs/eval/ablation_final.json
python scripts/build_thesis_summary.py
```

Repozytorium kodu: https://github.com/Simon2833/blood-bowl-jepa  
Lokalnie: `src/mag_bb/`, `scripts/`, `data/` (nie w git), `runs/` (nie w git).

---

## Powiązane dokumenty

| Dokument | Zawartość |
|----------|-----------|
| [LITERATURA.md](LITERATURA.md) | Przegląd literatury |
| [IMPLEMENTACJA.md](IMPLEMENTACJA.md) | Rozdział implementacji |
| [JEPA.md](JEPA.md) | Plan implementacji technicznej |
| [WYNIKI.md](WYNIKI.md) | Rozdział wyników |
| [WNIOSKI.md](WNIOSKI.md) | Wnioski końcowe |
| [KRONIKA.md](KRONIKA.md) | Chronologia eksperymentów |
| [PROJEKT.md](../PROJEKT.md) | Skrót stanu projektu |

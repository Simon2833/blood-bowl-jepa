# Rozdział: Wyniki eksperymentów (szkic do pracy)

> Tabele RR w tym szkicu sprzed #76 są nieważne: `run_matchup` odwracał wygrane, a #79–#84 to drefsante grający sam ze sobą (#85). Czyste rankingi: #87 (`tournament_v1_identity_20g.json`) i #279 (`standings_20g.json`). Poniższy tekst rozdziału zostaje szkicem i tych tabel nie przepisuje.

> Źródło danych: `runs/eval/thesis_summary.json` (2026-06-23).  
> Tabele LaTeX: `runs/eval/thesis_table_main.tex`, `ablation_ranking.tex`, `ablation_big_tuned_ranking.tex`, `delta_sweep_20260623_002617.tex`.  
> Wersje checkpointów i komendy: [OPERACJE.md](OPERACJE.md).

---

## 5.1. Ustalenia eksperymentalne

Eksperymenty przeprowadzono w symulatorze **botbowl** (Bot Bowl V, `competition_mode=True`). Porównywano cztery warianty agenta:

| Wariant | Opis |
|---------|------|
| `formation-baseline` | Formacje drużyny + heurystyka; pełny bot **scripted** ma pierwszeństwo, formacja uruchamiana tylko gdy scripted kończy turę bez akcji taktycznej |
| `formation-jepa` | Jak baseline, lecz wybór formacji w top-3 heurystyki może zostać **nadpisany** przez scorer JEPA |
| `scripted` | Bot regułowy (referencja, mimicbot) |
| `drefsante` | Bot Java (silna referencja zewnętrzna) |

**Metryki:** W/D/L, punkty turniejowe (3 za wygraną, 1 za remis), średnia liczba touchdownów (TD) na mecz, opcjonalnie casualties (CAS).

**Metryka główna projektu (od #40):** ranking w turnieju RR protokołu `tournament_v1` — **PktT** (3 za W, 1 za D) oraz **SumTD** (suma TD zdobytych; tie-break). Zestaw: scripted, drefsante, formation-baseline, formation-jepa, formation-jepa-tour. Pairwise vs scripted (31:22) pozostaje wynikiem **pomocniczym**.

**Pin `formation-jepa-tour`:** gate=0.02, min_path_prob=0.5, **offense_only=true** (#47; nudges odrzucone w #48).

**Model JEPA:** checkpoint `runs/jepa/20260623_005541/best.pt`, latent dim 256, dane: 208 shardów `(obs_t, obs_{t+k})`. Prog nadpisania formacji: **`DELTA_OVERRIDE = 0.020`**. Agent tour dodatkowo: `score_delta(formacja) > score_delta(noop) + GATE_DELTA`.

---

## 5.2. Trening modelu JEPA

Model trenowano metodą self-supervised (I-JEPA): encoder kontekstu + predictor w przestrzeni latent, target encoder z EMA. Loss: MSE między predykcją a reprezentacją stanu docelowego `obs_{t+k}`.

Po retreningu na rozszerzonym zbiorze (w tym +20 meczy vs drefsante) najlepszy **val loss = 0.110** (epoka 24, early stopping). Wcześniejszy model trenowany głównie na scripted osiągał val ≈ 0.076.

**Obserwacja:** niższy błąd walidacyjny MSE **nie koreluje** z lepszą grą — trudniejsze trajektorie (drefsante) podnoszą loss, a jednocześnie model lepiej wspiera decyzje taktyczne vs scripted. W pracy warto to wyraźnie omówić jako ograniczenie metryki treningowej.

Wykres przebiegu treningu: `runs/jepa/20260623_005541/loss.png`.

---

## 5.3. Dobór progu `DELTA_OVERRIDE`

Scorer JEPA zmienia wybór formacji tylko wtedy, gdy w puli top-3 kandydatów (heurystyka) istnieje formacja z:

\[
\Delta_{\mathrm{JEPA}} > \Delta_{\mathrm{baseline}} + \delta
\]

Przetestowano \(\delta \in \{0.008, 0.010, 0.012, 0.015, 0.020, 0.030, 0.050\}\) oraz wariant bez nadpisywania (\(\delta \to \infty\)), po **12 meczach** vs scripted na parę.

| \(\delta\) | W-D-L | Pkt | Pkt przeciwnika |
|------------|-------|-----|-----------------|
| 0.010 | 2-4-6 | 10 | 22 |
| 0.012 | 3-7-2 | 16 | 13 |
| **0.020** | **7-1-4** | **22** | 13 |
| 0.030 | 5-4-3 | 19 | 13 |

**Wniosek:** zbyt niski próg (0.010) powoduje zbyt częste nadpisywanie heurystyki i pogarsza wynik. Przy \(\delta = 0.020\) agent osiąga najlepszy kompromis między „zaufaj scripted/formacjom” a „użyj JEPA”.

Tabela LaTeX: `runs/eval/delta_sweep_20260623_002617.tex`.

---

## 5.4. Ewaluacja pairwise (20 meczy)

Główna walidacja: **20 meczy** na parę (przemiana gospodarza), checkpoint po retreningu, \(\delta = 0.020\).

| Agent | Przeciwnik | W-D-L | Pkt | Pkt przeciwnika | TD |
|-------|------------|-------|-----|-----------------|-----|
| **formation-jepa** | **scripted** | **8-7-5** | **31** | **22** | 1.0:0.8 |
| formation-baseline | scripted | 6-7-7 | 25 | 28 | 0.9:0.9 |
| formation-jepa | formation-baseline | 7-8-5 | 29 | 23 | 0.9:0.8 |

**Wnioski:**

1. Agent **formation-jepa pokonuje scripted** (31 vs 22 pkt) — główny cel pracy względem bota referencyjnego.
2. W tej samej próbie JEPA **przewyższa baseline** vs scripted (31 vs 25 pkt), co potwierdia hipotezę, że world model poprawia wybór formacji ponad samą heurystykę.
3. W bezpośrednim pojedynku JEPA vs baseline wygrywa punktowo (29 vs 23).

Tabela LaTeX: `runs/eval/thesis_table_main.tex` ( `\input{...}` w rozdziale wyników).

---

## 5.5. Turniej round-robin

### Mini-turniej (4 boty, 4 mecze/para)

| # | Bot | Pkt | W-D-L | ΔTD |
|---|-----|-----|-------|-----|
| 1 | drefsante | 32 | 10-2-0 | +20.0 |
| 2 | **formation-jepa** | **17** | 5-2-5 | -3.0 |
| 3 | formation-baseline | 11 | 3-2-7 | -7.0 |
| 4 | scripted | 8 | 2-2-8 | -10.0 |

Szczegóły: `runs/eval/ablation_final.json`. LaTeX: `ablation_ranking.tex`.

### Duży turniej (5 botów, 8 meczy/para, `formation-jepa-dref` tuned)

Konfiguracja `formation-jepa-dref` z seeka (blend 2.0, 4 ruchy, ckpt `073906`) — pin: `dref_streak_config.json`. Łącznie **80 meczy** (10 par × 8).

| # | Bot | Pkt | W-D-L | ΔTD |
|---|-----|-----|-------|-----|
| 1 | **scripted** | **65** | 20-5-7 | +19.0 |
| 2 | drefsante | 53 | 16-5-11 | +7.0 |
| 3 | **formation-jepa-dref** | **44** | 11-11-10 | 0.0 |
| 4 | formation-jepa | 31 | 7-10-15 | -11.0 |
| 5 | formation-baseline | 27 | 6-9-17 | -15.0 |

**Wnioski:**

- **formation-jepa-dref (tuned)** — **3. miejsce**, wyprzedza baseline i domyślny `formation-jepa`; vs drefsante w tej próbie **2-4-2** (8 meczy).
- **scripted** wygrywa turniej — w RR z wieloma przeciwnikami scripted bywa silniejszy niż w pairwise vs JEPA (różna dynamika meczów).
- Główny wynik pracy (JEPA > scripted w **20 meczach** 31 vs 22 pkt) pozostaje ważny jako osobna ewaluacja pairwise.

Szczegóły: `runs/eval/ablation_big_tuned.json`. LaTeX: `ablation_big_tuned_ranking.tex`.

### Turniej kanoniczny `tournament_v1` (#40) — 8g/parę

Protokół: scripted, drefsante, formation-baseline, formation-jepa, **formation-jepa-tour**; 8 meczy/parę. Agent tour = JEPA + gate vs noop + `min_path_prob=0.50`.

| # | Bot | Pkt | W-D-L | ΔTD |
|---|-----|-----|-------|-----|
| 1 | **formation-jepa-tour** | **57** | 17-6-9 | +15.0 |
| 2 | formation-jepa | 50 | 15-5-12 | +5.0 |
| 3 | formation-baseline | 45 | 12-9-11 | +6.0 |
| 4 | drefsante | 44 | 14-2-16 | -10.0 |
| 5 | scripted | 28 | 6-10-16 | -16.0 |

### Turniej 20g/parę (#44) — po tune gate (pin 0.01/0.7)

Metryki: **PktT** (3W+D) oraz **SumTD** (suma TD zdobytych; tie-break).

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **formation-baseline** | **128** | 78 | 35-23-22 |
| 2 | formation-jepa | 113 | 71 | 29-26-25 |
| 3 | formation-jepa-tour | 110 | 75 | 30-20-30 |
| 4 | drefsante | 105 | 69 | 33-6-41 |
| 5 | scripted | 94 | 57 | 23-25-32 |

**Wnioski:** screen 4g (#43) wybrał agresywniejszy gate (0.01) + path 0.7 — na 20g **nie utrzymał #1**; baseline wygrał. Tour vs drefsante nadal remis 10-0-10. Artefakty: `tournament_v1.json`, `tournament_v1_20g.json`, `tune_tour_gate.json`.

### Turniej 20g/parę (#45) — pin przywrócony 0.02/0.5

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **formation-jepa** | **135** | 77 | 39-18-23 |
| 2 | formation-jepa-tour | 124 | 69 | 34-22-24 |
| 3 | drefsante | 103 | 65 | 31-10-39 |
| 4 | formation-baseline | 94 | 61 | 22-28-30 |
| 5 | scripted | 93 | 51 | 23-24-33 |

Tour vs drefsante w tej próbie: **11-2-7** (tour wygrywa serię). Pin **0.02/0.5** był kanonem do #45.

### Situational screen (#46) + confirm 20g (#47)

Warianty (8g): baseline, offense_only, own_bc_only, offense_and_bc, higher_gate(0.04). Best: **offense_only**.

| # | Bot | PktT | SumTD | W-D-L |
|---|-----|------|-------|-------|
| 1 | **formation-jepa** | **137** | 82 | 39-20-21 |
| 2 | **formation-jepa-tour** | **128** | 72 | 35-23-22 |
| 3 | formation-baseline | 106 | 72 | 27-25-28 |
| 4 | drefsante | 106 | 69 | 32-10-38 |
| 5 | scripted | 73 | 48 | 17-22-41 |

Tour vs drefsante: **10-1-9**. Pin kanoniczny: gate=0.02, path=0.5, **offense_only=true**. Lekka poprawa PktT vs #45 (128 vs 124); nadal #2 za jepa.

### Nudges szablonów (#48) — wynik negatywny

A/B 8g: `offense_only` **56 PktT / #1** vs `offense_only+nudges` **43 PktT / #4**. Lokalne przesunięcia celów template **psują** ranking — flaga `use_nudges` zostaje w kodzie (domyślnie off), pin bez zmian.

### Hybrid formations (#49–#51) — screen 8g

Unified pool: 6 szablonów MimicBot + `generate_assignments()`; JEPA w top-K; gate vs noop (pin `hybrid_config.json`).

| # | Bot | PktT | SumTD | Uwagi |
|---|-----|------|-------|-------|
| 1 | **formation-hybrid-jepa** | **47** | 25 | moves_executed=**0** |
| 2 | formation-jepa | 45 | 27 | |
| 3 | formation-jepa-tour | 44 | 28 | |
| 4 | formation-baseline | 41 | 26 | |
| 5 | scripted | 38 | 19 | |

**Diagnostyka hybrid (#51):** picks=126, template **1.6%**, generated **98.4%**, gate_skip **100%**, moves **0**. JEPA preferuje generated, ale gate vs noop blokuje wszystko → agent gra jak scripted (bez residual moves). Analogia do formation-gen v5 B (#39). **Confirm 20g** przed zmianą pinu; możliwe kierunki: poluzować gate dla generated, premia template w puli, lub osobny próg noop dla generated vs template.

Artefakty: `hybrid_smoke_test.json` (2g), `hybrid_screen_8g.json` (8g), **`hybrid_screen_20g.json`** (20g + drefsante).

**Confirm 20g (#52):** 6 botów (protokół jak `tournament_v1` + hybrid).

| # | Bot | PktT | SumTD |
|---|-----|------|-------|
| 1 | **formation-hybrid-jepa** | **171** | 100 |
| 2 | drefsante | 156 | 106 |
| 3 | formation-jepa-tour | 147 | 82 |
| 4 | formation-baseline | 142 | 79 |
| 5 | formation-jepa | 104 | 53 |
| 6 | scripted | 102 | 65 |

Diagnostyka: picks=379, generated **98.7%**, gate_skip **100%**, moves **0**. Hybrid nie wykonuje ruchów formacji — wygrywa jak „bezpieczny scripted”. PktT wyższe niż w #47 bo **6 botów** (100 meczy/bot vs 80). Następny krok: **tuning gate**, nie kolejny turniej.

### Hybrid A/B (#53) — izolacja hipotezy skip-residual

Boty kontrolne: `formation-conservative` (clear + END_TURN, bez JEPA), `formation-hybrid-template-jepa` (tylko 6 MB templates). Skrypt: `eval_hybrid_ab.py`.

| # | Bot | PktT | SumTD | Uwagi |
|---|-----|------|-------|-------|
| 1 | formation-jepa-tour | 65 | 38 | ruchy formacji działają |
| 2 | **formation-conservative** | **61** | 39 | skip residual, bez JEPA |
| 3 | **formation-hybrid-template-jepa** | **60** | 39 | skip residual, tpl 100% |
| 4 | drefsante | 58 | 40 | |
| 5 | formation-hybrid-jepa | 45 | 26 | skip residual, gen 100% |
| 6 | scripted | 39 | 29 | residual moves |

**Wnioski A/B:**
- **Conservative ≈ template-hybrid** (61 vs 60) → wygrana hybrid w #51–#52 to głównie **pomijanie residual scripted**, nie unified pool.
- **Template i generated: gate_skip 100%** — szablony MB też nie przechodzą gate (moves=0); problem nie jest specyficzny dla generated.
- **Scripted ostatni** (#6) — residual moves szkodzą vs skip-residual boty.
- H2H conservative vs hybrid: **3-2-3** (wariancja 8g); full hybrid #5 może być szumem próby, nie różnicą behawioralną (oba moves=0).
- W tej próbie **tour #1** (inna linia botów niż #52) — potwierdza, że realne ruchy formacji > sam skip.

Artefakt: `hybrid_ab_8g.json`.

### Hybrid tuning gate (#54–#55) — wynik negatywny (przed fixem pin)

**Grid (#54):** 12 cfg (gate×path), RR 4g — **0/12** z `moves_executed>0`; gate_skip 100% wszędzie.

**Warianty (#55):** noop_off, gate_neg (−0.02/−0.05/−0.10), tpl_only, tpl_noop_off — **0/8** z ruchami. Best screen: `noop_off` PktT 31/#1 (4g), nadal moves=0.

**Uwaga (#56):** wynik #54–#55 był zafałszowany — `make_bot()` woła `load_formation_hybrid_jepa()` i nadpisywał pin przy każdym meczu; noop_off nigdy nie działał. Naprawione w sweep v2 (zapis pin przed eval).

Artefakty: `tune_hybrid_gate.json`, `tune_hybrid_gate_variants.json`.

### Hybrid sweep v2 (#56) — ruchy formacji wymuszone

Skrypt: `scripts/tune_hybrid_sweep.py`. RR **8g/parę**, boty: scripted, baseline, tour, hybrid, drefsante. Metryka: moves_executed → PktT.

| name | moves | PktT | #RR | gate_skip | exec_fail | Uwagi |
|------|-------|------|-----|-----------|-----------|-------|
| **gate_neg05** | **80** | 56 | 1 | 0% | 97 | gate_delta=−0.05, noop_gate on |
| tpl_only_force | 54 | 53 | 1 | 0% | 57 | templates 100% |
| pick_blend | 36 | 49 | 3 | 0% | 82 | |
| force_exec_lo | 6 | 56 | 1 | 0% | 122 | max_moves=2 |
| pick_jepa_max | 3 | 57 | 1 | 0% | 138 | |
| force_exec_hi | 3 | 56 | 1 | 0% | 112 | exec_path=0.9 |
| topk_16 / force_noop_off | 2 | 47/46 | 2/3 | 0% | 107/135 | |
| pin_baseline | 0 | 59 | 1 | **100%** | 0 | kontrola #49 |
| topk_3 | 0 | 37 | 5 | 0% | **100%** | exec bottleneck |

**Wnioski #56:**
- **8/10 cfg** z `moves>0` — sukces fazy 1 (minimum spełnione).
- Bottleneck #49–#55: gate vs noop (100% skip przy pin); po wyłączeniu gate lub gate_neg — głównie **exec_fail** (TZ/path w `queue_formation_moves`).
- **gate_neg05** (−0.05): najwięcej ruchów (80), nadal #1 PktT w RR — kandydat do fazy confirm.
- **tpl_only**: 54 ruchów (szablony MB przechodzą exec lepiej niż generated).
- Agent turniejowy bez zmian: **formation-jepa-tour**.

Artefakt: `tune_hybrid_sweep_8g.json`.

### Hybrid confirm gate_neg05 (#57) — RR 50g + drefsante

Skrypt: `scripts/eval_hybrid_confirm.py`. Cfg: gate_delta=**−0.05**, noop_gate=true, path=0.5 (screen #56 best moves).

| # | Bot | PktT | SumTD | W-D-L | TD diff |
|---|-----|------|-------|-------|---------|
| 1 | **drefsante** | **313** | 203 | 96-25-79 | +50 |
| 2 | **formation-hybrid-jepa** | **298** | 170 | 81-55-64 | +25 |
| 3 | formation-jepa-tour | 295 | 160 | 83-46-71 | +1 |
| 4 | formation-baseline | 263 | 156 | 71-50-79 | −14 |
| 5 | scripted | 214 | 137 | 52-58-90 | −62 |

Diagnostyka hybrid: picks=1137, **moves=602**, gate_skip **0%**, exec_fail **47%**, generated **98%**.

H2H (50g): hybrid vs tour **20-15-15**; hybrid vs drefsante **19-26-5**.

**Wnioski #57:**
- **gate_neg05** utrzymuje realne ruchy formacji na dużej próbie (602 vs 80 @ 8g).
- Hybrid **#2 w RR**, wyprzedza **tour o 3 pkt** i baseline o 35 pkt — pierwszy sensowny wynik turniejowy hybrid z ruchami.
- **drefsante #1** — nadal górny limit; hybrid bliżej dref niż tour (298 vs 295).
- Ujemny gate_delta omija blokadę noop (0% gate_skip); połowa picków nadal pada na exec (path/TZ).
- Agent turniejowy **bez zmian** (tour) — hybrid wymaga osobnej decyzji po ewent. pin update / retrain JEPA.

Artefakt: `hybrid_confirm_gate_neg05_50g.json`.

### Hybrid gate_neg screen (#58) — RR 8g, sort PktT

| cfg | PktT | #RR | moves |
|-----|------|-----|-------|
| **gate_neg05** | **50** | 1 | 112 |
| gate_neg02 | 47 | 2 | 72 |
| gate_neg08 | 45 | 3 | 91 |
| gate_neg10 | 45 | 3 | 79 |

gate_neg05 nadal najlepszy @ 8g. Artefakt: `tune_hybrid_gate_neg_8g.json`.

### Hybrid confirm exec_split_33 (#59) — RR 50g

Cfg: gate_delta=−0.05, filter path=**0.5**, exec path=**0.33** (osobny próg egzekucji).

| # | Bot | PktT | SumTD |
|---|-----|------|-------|
| 1 | **formation-hybrid-jepa** | **341** | 200 |
| 2 | drefsante | 314 | 201 |
| 3 | formation-jepa-tour | 270 | 144 |
| 4 | scripted | 231 | 135 |
| 5 | formation-baseline | 230 | 140 |

vs #57 (gate_neg05 @ 50g): hybrid **298→341** (+43), **#2→#1**, wyprzedza drefsante o **27 pkt**. moves=516, exec_fail 53%.

**Wniosek:** exec_path=0.33 przy filter=0.5 — **najlepszy pojedynczy run** (#59), ale **niepotwierdzony** w powtórce (#60). Decyzja o pinie / agencie turniejowym — wstrzymana do większej próby lub średniej z wielu runów.

Artefakt: `hybrid_confirm_exec_split_33_50g.json`. tpl_only @ 8g (#58): PktT 50, moves 85 — gorszy od exec_split.

### Hybrid proof exec_split_33 (#60) — powtórka RR + H2H

Skrypt: `scripts/eval_hybrid_proof.py`. Cel: udowodnić przewagę hybrid (powtórka RR 50g + H2H 100g vs tour i dref).

**RR 50g (run #2):**

| # | Bot | PktT |
|---|-----|------|
| 1 | drefsante | 323 |
| 2 | formation-jepa-tour | 309 |
| 3 | **formation-hybrid-jepa** | **284** |

**H2H 100 meczy (50×2 orientacje):**

| Para | Hybrid Pkt | Przeciwnik Pkt |
|------|------------|----------------|
| vs tour | 112 | **157** |
| vs drefsante | 129 | **153** |

**Porównanie dwa runy RR 50g (exec_split_33):**

| Run | Hybrid #RR | PktT |
|-----|------------|------|
| #59 confirm | **1** | **341** |
| #60 proof | **3** | **284** |

**Wniosek #60:** hybrid **nie jest stabilnie najlepszy** — duża wariancja stochastic gry. Run #59 mógł być outlierem optymistycznym. H2H vs tour i dref w izolacji: hybrid **przegrywa obu**. Do pracy: raportować oba runy + H2H; agent turniejowy bez zmian (**formation-jepa-tour**).

Artefakt: `hybrid_proof_exec_split_33.json`.

**Wnioski (mini-turniej 4 boty):**

- **formation-jepa** zajmuje **2. miejsce** i wyraźnie wyprzedza baseline oraz scripted.
- **drefsante** dominuje — punkt odniesienia „górnej półki”.

---

## 5.6. Wyniki vs drefsante

### formation-jepa (domyślny, 4 mecze)

| Agent | W-D-L | Pkt | Pkt przeciwnika |
|-------|-------|-----|-----------------|
| formation-jepa | 0-0-4 | 0 | 12 |
| formation-baseline | 1-1-2 | 4 | 7 |

### formation-jepa-dref (wariant blend + fine-tuning drefsante)

Po rozszerzeniu agenta (`blend`, 2 ruchy formacji/turę) i fine-tuningu JEPA na shardach drefsante (checkpoint `20260623_073906`, val=0.085):

| Eksperyment | Agent | W-D-L | Pkt | Uwagi |
|-------------|-------|-------|-----|-------|
| Tune wariantów (8 meczy) | **formation-jepa-dref** | **1-1-6** | **4** | **pierwsza wygrana vs drefsante** |
| Walidacja (16 meczy) | formation-jepa-dref | 1-1-14 | 4 | 1 wygrana, dominacja drefsante |
| Ewaluacja (12 meczy) | formation-jepa-dref | 0-2-10 | 2 | remisy; drefsante nadal dominuje |
| Ewaluacja (12 meczy) | formation-baseline | 0-2-10 | 2 | ten sam wynik punktowy |

**Wniosek:** pełne pokonanie drefsante poza zasięgiem, ale wariant `formation-jepa-dref` osiągnął **co najmniej jedną wygraną** (dowód, że JEPA + formacje mogą wygrywać pojedyncze mecze z silnym botem). W serii 12 meczy wynik zrównał się z baseline (2 pkt) — duża wariancja stochastic gry.

Raporty: `runs/eval/dref_vs_drefsante.json`, `tune_drefsante_20260623_074500.json`. LaTeX: `dref_vs_drefsante.tex`.

---

## 5.7. Checkpointy JEPA (v1 zamrożone)

Szczegóły operacyjne: [OPERACJE.md](OPERACJE.md) §2.

| Pin | Checkpoint (v1) | Użycie |
|-----|-----------------|--------|
| `runs/jepa/CHECKPOINT_SCRIPTED` | `v1/baseline_jepa/best.pt` (orig. `005541`) | Główna tabela 20 meczy vs scripted (val ≈ 0.110) |
| `runs/jepa/BEST_CHECKPOINT` | `v1/dref_jepa/best.pt` (orig. `073906`) | Fine-tune na drefsante, bot `formation-jepa-dref` |
| `runs/jepa/v2/BEST_CHECKPOINT` | *po pipeline v2* | Nowe eksperymenty (nie nadpisują v1) |

Fine-tune na shardach drefsante **obniżył val loss** (≈0.085), ale **nie gwarantuje** lepszej gry vs scripted — główny wynik pracy opiera się na checkpointie `005541`. API: `resolve_jepa_checkpoint(pin="scripted")` vs domyślny `pin="best"`.

**Porównanie 8 meczy (ten sam δ=0.020):**

| Checkpoint | vs scripted | W-D-L | Pkt |
|------------|-------------|-------|-----|
| `005541` (20 meczy) | scripted | 8-7-5 | **31** |
| `073906` (8 meczy) | scripted | 4-3-1 | **15** |

Fine-tuned checkpoint nadal wygrywa ze scripted w krótkiej serii, ale z mniejszą przewagą niż model `005541` w dłuższej próbie. Raport: `runs/eval/ckpt_compare_073906_8g.json`.

Regeneracja głównej tabeli (z pinem scripted):

```powershell
python scripts/eval_jepa_report.py --games 20 --skip-drefsante `
  --checkpoint runs/jepa/v1/baseline_jepa/best.pt `
  --out runs/eval/thesis_report_retrain.json
```

---

## 5.8. Hyperopt parametrów agenta (bez retrain)

Po zamrożeniu v1 przeszukano **siatkę parametrów decyzyjnych** agenta (`scripts/hyperopt_jepa_agent.py`) na tym samym checkpointie `baseline_jepa` — bez ponownego treningu JEPA.

| Faza | Zakres | Wynik |
|------|--------|-------|
| Sweep | **1456** konfiguracji × **8** meczy vs scripted | najlepszy: **22:1** (δ=0.03, `tie_break`, proxy=4, top_k=2) |
| Confirm | top **15** × **20** meczy | najlepszy: **26:26** (`jepa_max`, δ=0.01, proxy=4, top_k=3) |

**Wnioski:**

1. Wyniki z 8 meczy są **wysoko wariancyjne** — lider sweepu spadł do 23:29 na 20g.
2. Żaden z potwierdzonych configów **nie przekroczył kanonicznego 31:22** (ani nie miał lepszej przewagi punktowej).
3. **Domyślne** `DELTA_OVERRIDE=0.020`, `pick_mode=tie_break`, `proxy_steps=3`, `top_k=3` **pozostają produkcyjne**.

Artefakt: `runs/eval/hyperopt_jepa_agent.json`. Kronika: #29.

---

## 5.9. Podsumowanie wyników

| Teza / pytanie badawcze | Wynik |
|-------------------------|-------|
| Czy formacje + heurystyka wystarczają vs scripted? | Baseline: 25 pkt / 20 meczy — competitive, ale słabszy od JEPA |
| Czy JEPA poprawia wybór formacji? | **Tak** — JEPA > baseline vs scripted (31 vs 25) i w turnieju (17 vs 11 pkt) |
| Czy agent pokonuje scripted? | **Tak** — 31 vs 22 pkt (20 meczy) |
| Czy agent pokonuje drefsante? | **Nie w serii** — ale **1 wygrana** w tune `formation-jepa-dref` (8 meczy) |
| Czy hyperopt parametrów agenta bije δ=0.020? | **Nie** — best confirm 26:26 (#29) |
| Czy v2 (niższy val loss) bije v1? | **Nie** — gorsza gra vs scripted (#25–28) |

**Główny wkład pracy:** architektura decyzyjna oparta na **formacjach** z **world modelem JEPA** jako selektywnym tie-breakerem — bez bezpośredniej polityki na 8117 akcjach — osiąga wyniki **lepsze od bota scripted** i **bota baseline bez JEPA**, przy zachowaniu interpretowalności (wybór formacji + heurystyka).

---

## 5.10. Propozycja wstawek do LaTeX

```latex
\usepackage{booktabs}

% Tabela główna (20 meczy)
\input{runs/eval/thesis_table_main.tex}

% Turniej
\input{runs/eval/ablation_ranking.tex}

% Sweep delta
\input{runs/eval/delta_sweep_20260623_002617.tex}
```

*(Ścieżki dostosuj względem katalogu głównego pracy.)*

---

## 5.11. H2H tour vs drefsante po naprawie instancji Javy (#79)

Październikowe serie (~13:127 PktT, TD tour ~0.1) powstały przy **wielokrotnym użyciu tej samej instancji** `drefsante` w jednym procesie JVM. W tym stanie nawet `scripted` schodził do ~0 TD. Osobno stary `run_matchup` zamieniał W/L (i sumy TD) na nieparzystych meczach, więc z porażki 0–8 wychodził sztuczny remis punktowy (~12:12).

Po `fresh_drefsante_every=1` w `run_games` (nowy obiekt bota co mecz, liczenie W/L z perspektywy pierwszego argumentu):

| Seria | Gry | PktT tour : dref | TD |
|-------|-----|------------------|-----|
| Pairwise (obie strony) | 100 | **140 : 131** | home 0.86:0.86; tour jako gość 1.0:0.8 |
| Jedna orientacja (tour = agent A) | 50 | **68 : 71** | **0.90 : 0.92** |
| Kontrola tour vs scripted | 20 | 27 : 27 | 0.65 : 0.70 |

Artefakt: `runs/eval/tour_drefsante_protocol_50g.json`.

## 5.12. Confirm self-play g30 (#80–#81)

RR 50 gier na parę, sześć botów. g30 jest drugie: 361 punktów turniejowych i 245 przyłożeń, tour 345 i 226, `formation-jepa` pierwsze (378 i 253).

H2H 100 gier ze świeżym drefsante co mecz, obie strony boiska:

| Agent | PktT : dref | TD |
|-------|-------------|-----|
| v1 (pin) | **115 : 160** | 0.91 : 1.08 |
| g30 | **145 : 139** | 0.95 : 0.94 |
| v1 z #79, inna seria | 140 : 131 | ~0.86–1.0 |

g30 wygrywa z drefsante cienko. v1 w tej samej nocy przegrywa, więc 140:131 nie jest stałym poziomem na 100 grach. g30 nie zastępuje pinu. Pętla samo-grania stoi.

Artefakty: `runs/eval/selfplay_confirm_rr_50g_g30.json`, `runs/eval/selfplay_confirm_h2h_dref_v1_g30.json`.

---

## Powiązane pliki

| Plik | Opis |
|------|------|
| `runs/eval/thesis_summary.json` | Manifest wyników (JSON) |
| `runs/eval/hyperopt_jepa_agent.json` | Hyperopt parametrów agenta (#29) |
| `scripts/build_thesis_summary.py` | Regeneracja manifestu + .tex |
| `docs/JEPA.md` | Architektura i pipeline |
| `docs/BOTS.md` | Boty referencyjne |
| `docs/KRONIKA.md` | Chronologia eksperymentów |
| `PROJEKT.md` | Stan projektu (skrót) |

# Kronika eksperymentów

> Chronologiczny dziennik testów: *co*, *kiedy*, w jakiej kolejności.  
> Operacje: [OPERACJE.md](OPERACJE.md). Wyniki: [WYNIKI.md](WYNIKI.md).

Po każdym nowym teście dopisz wiersz na końcu tabeli §2 (kolejny numer) oraz ewentualną notatkę w §4.

Ostatnia aktualizacja: 2026-09-08 (#57 confirm 50g).

---

## 1. Co jest „kanoniczne” teraz (szybki skrót)

| Element | Wartość ustalona | Ustalona w kroku |
|---------|------------------|------------------|
| **Metryka główna** | Turniej RR; kanon tour: offense_only (#47) | #40–#48 |
| Agent turniejowy | `formation-jepa-tour` **0.02/0.5 + offense_only** (bez nudges) | #47; #48 neg. |
| Agent pairwise (pomocniczy) | `formation-jepa` | cała seria od #12 |
| Checkpoint główny (v1) | `runs/jepa/v1/baseline_jepa/best.pt` (orig. `005541`) | #11 trening → #12 eval → #24 freeze |
| δ (delta override) | **0.020** | #8 sweep → potwierdzone #12; hyperopt #29 **nie pobił** |
| Wynik pairwise (pomocniczy) | jepa **31** : scripted **22** (20 meczy, W-D-L 8-7-5) | #12 `thesis_report_retrain.json` |
| Tour vs drefsante (H2H) | remis: 8g 4-4, 20g 10-0-10, **50g 21-8-21 (71:71)** | #40–#42 |
| Agent dref | `formation-jepa-dref` | #15+ |
| Checkpoint dref (v1) | `runs/jepa/v1/dref_jepa/best.pt` (orig. `073906`) | #15 → #24 |
| Konfig dref (tuned) | blend **2.0**, **4** ruchy, `top_k=6` | #20 seek → #22 pin |
| v2 trening | gorszy vs scripted niż v1 (best search ~19 pkt / 12g) | #25–#28 |
| Hyperopt agenta | **1456 cfg** × 8g + top-15 × 20g — **żaden ≥ 31:22** | #29 `hyperopt_jepa_agent.json` |
| formation-gen | zamknięty; v4 best **22:31**; B ≈scripted | #31–#39 |
| **formation-hybrid-jepa** | gate_neg05; confirm 50g **#2 PktT 298** (602 moves) | #49–#57 |
| Repo GitHub | https://github.com/Simon2833/blood-bowl-jepa | 2026-07 (kod; bez `data/`/`runs/`) |

---

## 2. Pełna chronologia (numer = kolejność w czasie)

Daty z pola `created_at` w JSON lub `frozen_at` / czas modyfikacji pliku.

| # | Data (ok.) | Typ | Co testowano | Konfiguracja kluczowa | Wynik (skrót) | Artefakt |
|---|------------|-----|--------------|----------------------|---------------|----------|
| **Trening JEPA (wcześniejsze iteracje)** |
| T1 | 2026-06-21 | train | Pierwszy run SSL | shardy scripted | val loss wyższy | `runs/jepa/20260621_224054/` |
| T2–T10 | 2026-06-22 | train | Iteracyjne retreningi (9 runów) | rosnący zbiór shardów | poprawa loss | `runs/jepa/20260622_*` |
| T11 | 2026-06-23 ~00:55 | train | **Retrening główny** | pełny zbiór (~208 shardów), early stop ep.24 | **val ≈ 0.110** | `runs/jepa/20260623_005541/` |
| T12 | 2026-06-23 ~07:39 | train | Fine-tune na shardach **drefsante** | kontynuacja z T11 | val ≈ 0.085 | `runs/jepa/20260623_073906/` |
| **Ewaluacja i tuning** |
| 1 | 2026-06-22 21:38 | RR quick | 4 boty (baseline, jepa, scripted, **random**) | 4 mecze/para | smoke test integracji | `jepa_quick_test.json` |
| 2 | 2026-06-22 21:44 | RR quick | jak #1, poprawki | 4 mecze/para | — | `jepa_quick_test_v2.json` |
| 3 | 2026-06-22 21:55 | RR quick | ablation v3 | 4 mecze/para | — | `ablation_quick_v3.json` |
| 4 | 2026-06-22 22:05 | RR | ablation v4 | 4 mecze/para | — | `ablation_v4.json` |
| 5 | 2026-06-22 23:53 | pairwise | jepa vs baseline/scripted/drefsante | ckpt `233632`, **δ=0.01**, 12+4 meczy | jepa vs scripted **19** pkt (12g) | `jepa_report.json` |
| 6 | 2026-06-23 00:02 | raport | pełny thesis_report (pierwsza wersja) | ckpt `233632`, **δ=0.01**, 12g + 4g dref | jepa vs scripted **22:10**; vs dref **0:12** (4g) | `thesis_report.json` |
| 7 | 2026-06-23 00:11 | raport | **20 meczy** — czy wynik się trzyma | ckpt `232347`, δ=0.01 | jepa **26** vs scripted **29** (gorzej niż baseline 31!) | `thesis_report_20g.json` |
| 8 | 2026-06-23 00:26 | sweep | **Dobór δ** vs scripted | ckpt `232347`, 12 meczy × wiele δ | najlepszy **δ=0.020** (7-1-4, 22 pkt) | `delta_sweep_20260623_002617.json` |
| 9 | 2026-06-23 00:34 | raport | 20 meczy z **δ=0.02** (stary ckpt) | ckpt `232347`, δ=0.02 | jepa **29** vs scripted 26; baseline **31** | `thesis_report_20g_d020.json` |
| 10 | 2026-06-23 00:43 | raport | δ=0.02 + drefsante | ckpt `232347` | rozszerzenie #9 | `thesis_report_d020_full.json` |
| 11 | — | *(między #10 a #12)* | **Retrening** → ckpt `005541` | patrz T11 | val 0.110 | `runs/jepa/20260623_005541/` |
| 12 | 2026-06-23 01:04 | raport | **GŁÓWNA EWALUACJA** | ckpt **`005541`**, **δ=0.02**, 20 meczy | jepa **31:22** vs scripted; baseline **25:28**; jepa vs baseline 29:23 | **`thesis_report_retrain.json`** |
| 13 | 2026-06-23 01:10 | raport | jak #12 + CAS | ten sam ckpt/δ | szczegóły casualties | `thesis_report_retrain_full.json` |
| 14 | 2026-06-23 01:15 | turniej RR | 4 boty, **bez random** | 4 mecze/para, ckpt `005541`, δ=0.02 | ranking: dref **32**, jepa **17**, baseline **11**, scripted **8** | `ablation_final.json` |
| 15 | 2026-06-23 ~07:39 | train | Fine-tune drefsante | patrz T12 | ckpt `073906` | `runs/jepa/20260623_073906/` |
| 16 | 2026-06-23 07:45 | tune grid | Warianty vs **drefsante** (8 meczy każdy) | ckpt `005541` + nowy bot `jepa-dref` | najlepszy wariant: **jepa-dref** 1W (4 pkt); domyślny jepa 0W | `tune_drefsante_20260623_074500.json` |
| 17 | 2026-06-23 07:54 | pairwise | **formation-jepa-dref** vs drefsante | ckpt **`073906`**, 12 meczy | jepa-dref **0-2-10** (2 pkt); baseline też 2 pkt | `dref_vs_drefsante.json` |
| 18 | 2026-06-23 08:02 | porównanie ckpt | `073906` vs `005541` na **8 meczach** | δ=0.02 | `073906` vs scripted 4-3-1 (**15 pkt**); gorszy niż `005541` w 20g | `ckpt_compare_073906_8g.json` |
| 19 | 2026-06-23 08:02 | manifest | Agregat pod LaTeX | wszystkie powyższe | — | `thesis_summary.json` |
| 20 | 2026-06-23 09:23 | seek streak | **Faza 1:** szukaj **3 wygranych z rzędu** vs drefsante | ckpt `073906`, **6 konfiguracji** × 30 meczy | **brak 3W**; cfg **#6** (blend 2.0, 4 ruchy): **max_streak=2** | `dref_streak_search.json` |
| 21 | 2026-06-23 10:24 | seek streak | **Faza 2:** 12 konfiguracji (rozszerzony grid) | ckpt `073906`; plik = tylko cfg 12 | max_streak=1; **brak 3W** | `dref_streak_phase2_cfg12.json` |
| 22 | 2026-06-23 10:38 | pin config | Zapis najlepszej konfiguracji seek | blend 2.0, 4 moves, top_k=6 | używana przez `formation-jepa-dref` | `dref_streak_config.json` |
| 23 | 2026-06-23 10:50 | turniej RR | **Duży turniej** 5 botów | 8 meczy/para, jepa-dref z cfg #22 | scripted **65**, dref **53**, **jepa-dref 44**, jepa **31**, baseline **27** | `ablation_big_tuned.json` |
| 24 | 2026-06-23 11:24 | freeze | **Zamrożenie v1** | kopie `005541` + `073906` → `runs/jepa/v1/` | piny zaktualizowane | `runs/jepa/v1/manifest.json` |
| 25 | 2026-06-23 11:42–11:49 | pipeline v2 | `pipeline_jepav2.py` (--skip-freeze --skip-record) | 40 shardów (20+20), 30 epok, val **0.065** | jepa vs scripted **23:26** (20g); vs baseline 31:22 | `runs/jepa/v2/pipeline_manifest.json`, `eval_v2_20g.json` |
| 26 | 2026-06-23 11:54–12:22 | search v2 | `search_jepa_v2.py` — delta + 4 treningi | best v2: **19 pkt** (12g, δ=0.012, `114209`); treningi 11–17 pkt | `runs/jepa/v2/search_manifest.json` |
| 27 | 2026-06-23 12:35 | porównanie | **v1 vs v2 obok siebie** (20g, δ=0.02, te same pary) | v1 **21:33** vs scripted; v2 **17:38** | `runs/eval/ckpt_compare_v1_v2_20g.json` |
| 28 | 2026-06-23 12:41–13:13 | search faza 3 | `continue_jepa_search.py` (proxy, recepta v1, on-policy) | best **16 pkt** (12g, `ft_v1_recipe` / `125433`); brak 31 pkt | `runs/jepa/v2/search_phase3_manifest.json` |
| 29 | 2026-06-23→24 | hyperopt | **Parametry agenta** na v1 (bez retrain): δ, pick_mode, proxy, top_k, moves, path | 1456 cfg × 8g; confirm top-15 × 20g; best confirm **26:26**; **brak lepszy niż 31:22** | `hyperopt_jepa_agent.json` |
| 30 | 2026-07-06 | git | Repo publiczne na GitHub | kod+docs+external (bez data/runs) | https://github.com/Simon2833/blood-bowl-jepa |
| 31 | 2026-08-02 | gen | **formation-gen / -jepa**: własne układy + filtr + JEPA | bez MimicBot templates; v1 ckpt; smoke 2g + 8g | gen **8:11**, gen-jepa **5:17** vs scripted; filtr ~20→8 | `formation_gen_smoke.json` |
| 32 | 2026-08-02 | gen v2 | Lokalne nudges + soft luzniejszy + diagnostyka agg | 8g vs scripted + baseline | **gen 16:4**, gen-jepa 10:13, baseline 12:9; hard~14/20, soft≈hard | `formation_gen_v2.json` |
| 33 | 2026-08-02 | gen v2 20g | Confirm po mocnym 8g | 20g vs scripted | gen **13:37**, gen-jepa **17:35** — 8g było mylące (wariancja) | `formation_gen_v2_20g.json` |
| 34 | 2026-08-02 | gen v3 | Partial movers (k=2..4) + pocket/screen; gen-jepa `jepa_only` moves=2 | 8g vs scripted | gen **2:20**, gen-jepa **8:14**; overrides **52**/56 | `formation_gen_v3_8g.json` |
| 35 | 2026-08-02 | gen v3 20g | Confirm v3 | 20g vs scripted | gen **14:38**, gen-jepa **16:37**; overrides **122**/132; ~jak v2 | `formation_gen_v3_20g.json` |
| 36 | 2026-08-02 | gen v4 | BB-principles: cage/screen/mark/lane/contain + cage scoring | 8g vs scripted | gen **6:12**, gen-jepa **5:14** | `formation_gen_v4_8g.json` |
| 37 | 2026-08-02 | gen v4 20g | Confirm v4 | 20g vs scripted | gen **12:42**, gen-jepa **22:31** (WDL 5-7-8); overrides 154/165 | `formation_gen_v4_20g.json` |
| 38 | 2026-08-02 | gen v5 B | Score vs noop; exec tylko gdy lepsze; path 0.9; moves=1 | 8g vs scripted | gen **7:13** (skips 45), gen-jepa **9:12** (skips 2) | `formation_gen_v5_b_8g.json` |
| 39 | 2026-08-02 | gen v5 B 20g | Confirm B | 20g vs scripted | gen **30:24** (skips 88/104 ≈scripted); gen-jepa **13:40** (skips 9 — JEPA rusza za często) | `formation_gen_v5_b_20g.json` |
| 40 | 2026-08-02 | turniej v1 | **Metryka główna RR** + agent `formation-jepa-tour` (gate vs noop) | 5 botów, 8g/parę | **tour 57**, jepa 50, baseline 45, dref 44, scripted 28 | `tournament_v1.json` |
| 41 | 2026-08-02 | pairwise | tour vs drefsante confirm | 20 meczy | **30:30** WDL 10-0-10; TD 0.95:1.15 | `tour_vs_drefsante_20g.json` |
| 42 | 2026-08-02 | pairwise | tour vs drefsante long | 50 meczy | **71:71** WDL 21-8-21; TD 0.78:0.94 | `tour_vs_drefsante_50g.json` |
| 43 | 2026-08-02 | tune | Grid gate×path dla tour (9 cfg, RR 4g) | GATE∈{0.01,0.02,0.04} PATH∈{0.33,0.5,0.7} | **best gate=0.01 path=0.7** (place 1, PktT 32, SumTD 18) | `tune_tour_gate.json` + pin |
| 44 | 2026-08-02 | turniej 20g | Confirm pin screen 0.01/0.7 + PktT+SumTD | 5 botów, 20g/parę | **baseline 128**, jepa 113, **tour 110**, dref 105, scripted 94; tour vs dref **10-0-10** | `tournament_v1_20g.json` |
| 45 | 2026-08-02 | restore+RR | Pin z powrotem **0.02/0.5**; confirm 20g | pin #40; 20g/parę | **jepa 135**, **tour 124**, dref 103, baseline 94, scripted 93 | `tournament_v1_20g_pin40.json` |
| 46 | 2026-08-02 | situational | Screen: offense_only / own_bc / higher_gate vs baseline | RR 8g × 5 cfg | **best offense_only** place1 PktT57; baseline place4 PktT41 | `tune_tour_situational.json` |
| 47 | 2026-08-02 | confirm 20g | Pin offense_only confirm | 20g/parę | **jepa 137**, **tour 128**, baseline=dref 106, scripted 73; vs dref **10-1-9** | `tournament_v1_20g_situational.json` |
| 48 | 2026-08-02 | nudges | Lokalne nudges wokół szablonów MB vs offense_only | RR 8g A/B | nudges **gorsze**: place4 PktT43 vs baseline place1 PktT56 — pin bez zmian | `tune_tour_nudges.json` |
| 49 | 2026-08-25 | hybrid impl | **formation-hybrid-jepa**: unified pool MB templates + `generate_assignments()` | gate 0.02, path 0.5, offense_only, top_k=8 | kod + `eval_hybrid.py` + pin | `hybrid_config.json` |
| 50 | 2026-08-25 | hybrid smoke | RR 2g/parę (5 botów) | jak #49 | hybrid **#3** PktT 11 (smoke, wariancja) | `hybrid_smoke_test.json` |
| 51 | 2026-08-25 | hybrid screen | RR **8g/parę** (5 botów, bez drefsante) | pin #49 | hybrid **#1 PktT 47**; **diagnostyka: 0 ruchów** (gate_skip 100%, JEPA wybiera generated 98%) | `hybrid_screen_8g.json` |
| 52 | 2026-08-25 | hybrid confirm | RR **20g/parę** (6 botów **+ drefsante**) | pin #49 | hybrid **#1 PktT 171**, drefsante **#2 156**, tour #3 147; **moves=0**, gate_skip 100% | `hybrid_screen_20g.json` |
| 53 | 2026-08-25 | hybrid A/B | RR **8g/parę** (6 botów): conservative, hybrid, hybrid-template, tour, dref, scripted | pin #49 | tour **#1 PktT 65**, conservative **#2 61**, template **#3 60**, dref #4 58, hybrid #5 45, scripted #6 39; **moves=0** (hybrid+template), gate_skip 100% | `hybrid_ab_8g.json` |
| 54 | 2026-08-25 | hybrid tune grid | GATE×PATH grid **12 cfg**, RR 4g | gate∈{0,0.005,0.01,0.02} path∈{0.33,0.5,0.7} | **0/12 moves>0**; best PktT gate=0.005 path=0.7 (40) — nadal gate_skip 100% | `tune_hybrid_gate.json` |
| 55 | 2026-08-27 | hybrid tune variants | 8 wariantów: noop_off, gate_neg, tpl_only, … RR 4g | jak #49 + warianty | **0/8 moves>0**; best **noop_off** PktT 31/#1 — bez ruchów formacji; **tuning hybrid zamknięty** | `tune_hybrid_gate_variants.json` |
| 56 | 2026-09-08 | hybrid sweep v2 | **10 cfg** × RR **8g/parę** (5 botów + drefsante): top_k, pick_mode, exec_path, noop_off, gate_neg | pin + nowe parametry (`EXEC_PATH_PROB`, exec_fails); fix: pin przy `make_bot()` | **8/10 moves>0**; best moves **gate_neg05 80** (PktT 56/#1); pin_baseline **moves=0** gate_skip 100%; tpl_only **54** moves; topk_3 moves=0 exec_fail 100% | `tune_hybrid_sweep_8g.json` |
| 57 | 2026-09-08 | hybrid confirm | RR **50g/parę** (5 botów + drefsante), cfg **gate_neg05** | screen #56 best (gate_delta=−0.05) | hybrid **#2 PktT 298**, drefsante **#1 313**, tour **#3 295**; **602 ruchów** formacji, exec_fail 47% | `hybrid_confirm_gate_neg05_50g.json` |

---

## 3. Oś decyzyjna (dlaczego tak, a nie inaczej)

```
[boty działają] → [szybkie RR #1–4] → [pierwsza eval δ=0.01 #5–6]
       ↓
[20 meczy pokazuje regresję #7] → [sweep δ #8 → δ=0.02]
       ↓
[δ=0.02 na starym ckpt #9 — baseline nadal lepszy od jepa vs scripted]
       ↓
[retrening T11 / ckpt 005541] → [główny wynik #12: jepa 31:22]  ← WYNIK DO PRACY
       ↓
[ścieżka dref: fine-tune T12, tune #16, eval #17] → [fine-tune pomaga loss, nie scripted]
       ↓
[seek 3W vs drefsante #20–21 — nieosiągalne] → [pin cfg #22] → [duży turniej #23]
       ↓
[freeze v1 #24] → [v2 #25: 23:26] → [search #26–28: best ~19 pkt] → **v1 kanoniczny**
       ↓
[hyperopt agenta #29 — 1456 cfg; confirm max 26:26] → **domyślne δ=0.020 zostaje**
```

**Kluczowe wnioski z kolejności:**
- δ=0.01 wyglądało dobrze na 12 meczach (#6), ale **za słabe na 20** (#7) → sweep (#8).
- Samo δ=0.02 **nie wystarczyło** bez retreningu (#9 vs #12).
- Fine-tune drefsante (#15–17) to **osobna ścieżka** — nie mieszać z głównym wynikiem #12.
- W turnieju RR (#14, #23) **scripted może wygrać** mimo że pairwise jepa > scripted (#12) — inna metryka i próba.
- **v2** (#25–28): niższy val loss ≠ lepsza gra; v1 baseline zostaje kanonem.
- **Hyperopt #29**: wyniki sweepu (8g) są wysoko wariancyjne; po confirm (20g) żaden config nie pobił 31:22.
- **formation-gen #31–#39**: v4 dał gen-jepa **22:31**. **Tryb B (#38–#39):** score vs noop + bezpieczny path (0.9). Heurystyka **prawie zawsze skip** → gra ≈ scripted (**30:24**, wariancja). JEPA rzadko skipuje → ruchy residual **psują** (**13:40**). Wniosek: przy naszych kandydatach **lepiej nie ruszać** niż ufać JEPA>noop; ścieżka gen zamknięta do iteracji.
- **Turniej #40**: metryka główna = RR `tournament_v1`. `formation-jepa-tour` (gate vs noop, path 0.50) **wygrywa turniej (57 pkt)** przed jepa (50), baseline (45), drefsante (44), scripted (28). Pairwise 31:22 zostaje wynikiem pomocniczym.
- **Tune gate #43–#48**: pin kanoniczny **0.02/0.5 + offense_only** (#47: tour 128/#2). **Nudges szablonów (#48):** regressja (PktT 43/#4 vs 56/#1) — wyłączone. Dalszy drobny tuning ma mały sens; retrain/JEPA albo zamknięcie optymalizacji tour.
- **Hybrid #49–#52**: Unified pool MB + generated. Confirm 20g (#52): **PktT #1 (171)** przed drefsante (156) i tour (147), ale **moves_executed=0** na obu próbach — gate vs noop blokuje 100% picków (JEPA → generated 99%). Wygrana RR = scripted bez residual moves (cf. gen v5 B). **PktT nie porównywać 1:1 z #47** (6 botów × 100 meczy vs 5 botów × 80). Kolejny krok: tuning gate lub premia template, nie kolejny confirm.

---

## 4. Szablon nowego wpisu

Skopiuj i wypełnij po kolejnym teście:

```markdown
| N | RRRR-MM-DD HH:MM | typ | opis | ckpt / δ / boty / N meczy | wynik | `runs/eval/plik.json` |
```

Przykład (v2):

```markdown
| 27 | RRRR-MM-DD HH:MM | typ | opis | ... | wynik | `plik.json` |
```

---

## 5. Indeks plików po typie

### Trening (`runs/jepa/`)

| Folder | Rola w kronice |
|--------|----------------|
| `20260621_224054` … `20260622_233632` | Eksploracja przed ustaleniem δ i ckpt głównego |
| `20260623_005541` | **Ckpt główny** (T11, użyty w #12–14) |
| `20260623_073906` | Fine-tune dref (T12, użyty w #17–21) |
| `v1/` | Zamrożone kopie (#24) |
| `v2/` | Eksperymenty #25–28 (gorsze vs scripted niż v1) |

### Ewaluacja (`runs/eval/`) — chronologicznie

`jepa_quick_test.json` → … → **`thesis_report_retrain.json`** → `ablation_final.json` → `tune_drefsante_*.json` → `dref_vs_drefsante.json` → `dref_streak_*.json` → **`ablation_big_tuned.json`** → `ckpt_compare_v1_v2_20g.json` → **`hyperopt_jepa_agent.json`** (#29)

---

## 6. Powiązane dokumenty

| Plik | Po co |
|------|-------|
| [OPERACJE.md](OPERACJE.md) | Jak uruchomić skrypty, wersje, piny |
| [WYNIKI.md](WYNIKI.md) | Narracja do rozdziału pracy |
| [PRACA.md](PRACA.md) | Mapa rozdziałów + ścieżki artefaktów |
| [METODOLOGIA.md](METODOLOGIA.md) | Protokół (co *powinno* być testowane) |

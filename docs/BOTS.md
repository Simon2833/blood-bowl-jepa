# Boty referencyjne i własne

Cel: uruchomić, przeanalizować i wyciągnąć wzorce decyzyjne przed własnym agentem (formacje + JEPA).

Operacje: [OPERACJE.md](OPERACJE.md) · Kronika: [KRONIKA.md](KRONIKA.md).

## Standard konkursu (Bot Bowl V)

- Config: `bot-bowl.json` w botbowl (`size=11`, roster 16, drużyna `human`, pathfinding, `competition_mode`)
- Ewaluacja **główna**: turniej RR (`eval_tournament.py`). Pairwise vs scripted = wynik pomocniczy; silna referencja w RR: **drefsante**.

## Skąd pochodzą boty

| Bot | Źródło | Uwagi |
|-----|--------|-------|
| **scripted** | MimicBot (`scripted_bot.py`) | Bot **regułowy** — nie sieć. Formacje tylko na **setup** (Wedge/Zone na sztywno). |
| **mimicbot** | MimicBot (`MimicBotAgent`) | Sieć BC ucząca się naśladować scripted. Wagi opcjonalne. |
| **drefsante** | Blog autora + JAR | Java + pyjnius. Zwycięzca Bot Bowl IV/V. |
| **GrodBot / Minigrod** | Zewnętrzne (FFAI / GitHub) | **Nie zintegrowane** / usunięte — poza stackiem botbowl. |
| **formation-baseline** | **Nasz** kod na bazie ScriptedBot | Wybór 1 z 3 formacji w trakcie gry (heurystyka). |
| **formation-jepa** | **Nasz** | Baseline + JEPA tie-break. Wynik pairwise 31:22. |
| **formation-jepa-tour** | **Nasz** | JEPA + gate + **offense_only**. #47: 2. miejsce (128 PktT). |
| **formation-hybrid-jepa** | **Nasz** | Unified pool: templates + generated. JEPA arbiter. |
| **formation-hybrid-template-jepa** | **Nasz** | Jak hybrid, ale tylko 6 MB templates (A/B #53). |
| **formation-conservative** | **Nasz** | Kontrola A/B: clear residual + END_TURN, bez JEPA (#53). |
| **formation-jepa-dref** | **Nasz** | Wariant pod drefsante (blend, więcej ruchów). |
| **formation-gen** / **-jepa** | **Nasz** | Gen bez MimicBot templates (ścieżka zamknięta). |

**Szablony formacji** (Wedge, Line, Heavy Flank, Zone, Spread, Chevron) — z `default_formations.py` (MimicBot).  
**Logika wyboru i ruchów w trakcie tury** — `src/mag_bb/agents/formations.py` (nasze).

---

## Boty szczegółowo

### drefsante

- Zwycięzca Bot Bowl IV/V.
- Silnik: **Java** (`bloodbowl-0.4.jar`) + wrapper Python (`drefsante_bot.py`, pyjnius).
- Setup: `python scripts/setup_drefsante.py`
- Wolny — ewaluacje z `--quiet`.

### mimicbot

- Paper: [arXiv:2108.09478](https://arxiv.org/abs/2108.09478).
- Kod: `external/mimicbot-src/`.
- Wagi: `python scripts/setup_mimicbot.py` (BC od scripted).
- Do analizy bez wag: **scripted**.

### scripted

- `ScriptedBot` z mimicbot-src — bloki, podania, biegi, setup.
- Główny przeciwnik do wyniku **31:22**.

### random (wbudowany)

```python
import botbowl
botbowl.list_bots()  # m.in. 'random'
```

### formation-baseline (nasz)

- Dziedziczy po ScriptedBot.
- Gdy scripted planuje tylko `END_TURN` → wybór najlepszej z 3 formacji (heurystyka) + ruch.
- Ablation bez JEPA (25:28 vs scripted w głównej próbie).

```powershell
python scripts/play_match.py formation-baseline scripted --games 2
```

### formation-jepa (nasz — główny)

- Jak baseline; w top-3 heurystyki JEPA może nadpisać wybór (`score_delta` > δ).
- Domyślnie: `DELTA_OVERRIDE=0.020`, `pick_mode=tie_break`, `top_k=3`, `proxy_steps=3`.
- Checkpoint: `runs/jepa/CHECKPOINT_SCRIPTED` → v1 `baseline_jepa/best.pt`.
- **Główny wynik:** 31:22 vs scripted (20 meczy).

```powershell
python scripts/play_match.py formation-jepa scripted --games 8
```

### formation-jepa-tour (nasz — agent turniejowy)

- Jak `formation-jepa`, plus **gate vs noop**: ruch tylko gdy `score_delta(assignment) > score_delta(noop) + GATE_DELTA`.
- **Pin kanoniczny:** gate=0.02, path=0.5, **offense_only=true**, `use_nudges=false`.
- #47 confirm 20g: tour **128/#2**; #48 nudges: regressja — wyłączone.

```powershell
python scripts/eval_tournament.py --games 20 --quiet --out runs/eval/tournament_v1_20g_situational.json
```

### formation-hybrid-jepa (nasz — #49+)

- **Unified pool**: 6 szablonów MimicBot + kandydaci z `generate_assignments()`.
- `filter_and_rank()` (path legality) → JEPA w top-K (K=8) → gate vs noop (jak tour).
- Pin: `runs/eval/hybrid_config.json` (gate=0.02, path=0.5, offense_only).
- Diagnostyka w JSON: `hybrid_diagnostics` (template/generated picks, gate_skips, moves_executed).

**Screen 8g (#51) / confirm 20g (#52):** PktT **#1** (8g: 47; 20g+dref: **171** > drefsante 156), ale **moves_executed=0** na obu — gate odrzuca 100% picków. Wygrana ≈ scripted bez residual moves. **PktT 20g nie porównywać z #47** (6 botów).

**A/B #53:** `formation-conservative` (#2 PktT 61) ≈ `formation-hybrid-template-jepa` (#3 60) >> `scripted` (#6 39) — potwierdza hipotezę skip-residual. Template i generated: gate_skip 100%. Następny krok: tuning gate (source-dependent?) albo retrain.

```powershell
python scripts/play_match.py formation-hybrid-jepa scripted --games 8
python scripts/eval_hybrid.py --games 8 --quiet --out runs/eval/hybrid_screen_8g.json
python scripts/eval_hybrid.py --games 20 --quiet --with-drefsante  # confirm (wolne)
python scripts/eval_hybrid_ab.py --games 8 --quiet --out runs/eval/hybrid_ab_8g.json
```

### formation-gen / formation-gen-jepa (nasz — eksperyment, zamknięty)

- **Bez szablonów MimicBot.** ScriptedBot ma pierwszeństwo; formacja tylko przy `END_TURN`.
- **v4:** principia BB (cage/screen/mark/lane/contain).
- **v5 tryb B:** scoring **vs noop**; ruch tylko gdy score lepszy; egzekucja `path_to_move_actions` (prob≥0.9, max 1 ruch).
- Wyniki vs scripted (20g):
  - v4 #37: gen **12:42**, gen-jepa **22:31**
  - v5 B #39: gen **30:24** (score_skips ~85% → ≈scripted), gen-jepa **13:40** (JEPA za często egzekwuje)

```powershell
python scripts/eval_formation_gen.py --games 20 --quiet --bots formation-gen formation-gen-jepa --out runs/eval/formation_gen_v5_b_20g.json
```

### formation-jepa-dref (nasz — eksperyment)

- Tryb `blend`, `TOP_K=6`, więcej ruchów formacji.
- Pin: `dref_streak_config.json` (blend **2.0**, **4** ruchy, `min_path_prob=0.18`).
- Checkpoint: v1 `dref_jepa/best.pt`.
- **44 pkt** w dużym RR (#3); max **2W z rzędu** vs drefsante (brak 3W).

```powershell
python scripts/play_match.py formation-jepa-dref drefsante --games 8
```

## Ewaluacja

```powershell
# Metryka główna — turniej RR
python scripts/eval_tournament.py --games 8 --quiet --out runs/eval/tournament_v1.json

python scripts/eval_ablation.py --games 4
python scripts/round_robin.py --games 2 --out runs/eval/rr.json
python scripts/eval_jepa_report.py --games 20 --skip-drefsante
```

Domyślne boty turnieju: `TOURNAMENT_BOTS` w `eval/bots.py` (scripted, drefsante, baseline, jepa, jepa-tour).

## Setup

```powershell
python scripts/check_bots.py
python scripts/setup_drefsante.py
python scripts/setup_mimicbot.py       # opcjonalnie
```

## Katalog `external/`

```
external/
  drefsante/       # JAR + wrapper
  mimicbot-src/    # scripted + mimicbot + formacje
  grodbot/         # notatka (nie zintegrowany)
```

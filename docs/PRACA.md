# Mapa pracy magisterskiej (repo → rozdziały)

Spis treści i odnośniki do szkiców gotowych do przeniesienia do LaTeX.

**LaTeX (PW EE):** szablon [SP5LMA/EE-dyplom](https://github.com/SP5LMA/EE-dyplom) w `dyplom/` · instrukcja `dyplom/README-magisterka.md` · PDF: `dyplom/magisterka_przegląd_stanu_wiedzy.pdf` (po `.\scripts\build_dyplom_template.ps1 -Magisterka`).

**Kronika eksperymentów (kolejność testów):** [KRONIKA.md](KRONIKA.md)  
**Operacje (wersje, pipeline, raporty):** [OPERACJE.md](OPERACJE.md)  
**Plan tematu vs propozycja promotora:** [PLAN_TEMAT_PROMOTOR.md](PLAN_TEMAT_PROMOTOR.md)  
**Stan pisania / najbliższy plan LaTeX (pauza 2026-10-29):** [PISANIE.md](PISANIE.md)

---

## Szkice rozdziałów (`docs/`)

| Rozdział | Plik | Status |
|----------|------|--------|
| Streszczenie PL/EN | [STRESZCZENIE.md](STRESZCZENIE.md) | szkic |
| 1. Wstęp | [WSTEP.md](WSTEP.md) | szkic |
| 2. Przegląd literatury | [LITERATURA.md](LITERATURA.md) · `dyplom/tekst/literatura.tex` | tekst w LaTeX |
| 3. Metodologia | [METODOLOGIA.md](METODOLOGIA.md) | szkic |
| 4. Implementacja | [IMPLEMENTACJA.md](IMPLEMENTACJA.md) · [JEPA.md](JEPA.md) | szkic |
| 5. Wyniki | [WYNIKI.md](WYNIKI.md) | szkic |
| 6. Wnioski | [WNIOSKI.md](WNIOSKI.md) | szkic |
| Analiza residual / vs drefsante | [ANALIZA_RESIDUAL_DREFSANTE.md](ANALIZA_RESIDUAL_DREFSANTE.md) | notatka 2026-08-04 |

---

## Artefakty eksperymentalne

| Typ | Ścieżka |
|-----|---------|
| Manifest wyników | `runs/eval/thesis_summary.json` |
| Ewaluacja pairwise (pomocnicza) | `runs/eval/thesis_report_retrain.json` |
| **Turniej RR (metryka główna, 8g)** | `runs/eval/tournament_v1.json` (#40 tour #1) |
| **Turniej RR 20g (pin screen, odrzucony)** | `runs/eval/tournament_v1_20g.json` (#44 baseline #1) |
| **Turniej RR 20g (offense_only)** | `runs/eval/tournament_v1_20g_situational.json` (#47) |
| Situational tune | `runs/eval/tune_tour_situational.json` |
| Hyperopt agenta (#29) | `runs/eval/hyperopt_jepa_agent.json` |
| vs drefsante (jepa-dref) | `runs/eval/dref_vs_drefsante.json` |
| Tune vs drefsante | `runs/eval/tune_drefsante_20260623_074500.json` |
| Turniej RR (mini) | `runs/eval/ablation_final.json` |
| Turniej RR (historyczny #23) | `runs/eval/ablation_big_tuned.json` |
| Seek 3W vs drefsante | `runs/eval/dref_streak_search.json` |
| Konfig tuned jepa-dref | `runs/eval/dref_streak_config.json` |
| Sweep δ | `runs/eval/delta_sweep_20260623_002617.json` |
| Porównanie v1 vs v2 | `runs/eval/ckpt_compare_v1_v2_20g.json` |
| Checkpoint JEPA (vs scripted) | `runs/jepa/v1/` + `CHECKPOINT_SCRIPTED` |
| Checkpoint JEPA (vs drefsante) | `runs/jepa/v1/` + `BEST_CHECKPOINT` |
| Checkpoint JEPA v2 | `runs/jepa/v2/BEST_CHECKPOINT` |
| Kod (GitHub) | https://github.com/Simon2833/blood-bowl-jepa |

---

## Tabele LaTeX (`runs/eval/`)

| Tabela | Plik |
|--------|------|
| Główna (20 meczy) | `thesis_table_main.tex` |
| Turniej | `ablation_ranking.tex` |
| Turniej duży | `ablation_big_tuned_ranking.tex` |
| Sweep delta | `delta_sweep_20260623_002617.tex` |
| Pełny raport + CAS | `thesis_report_retrain_full.tex` |
| vs drefsante (dref) | `dref_vs_drefsante.tex` |
| **Master (wszystkie `\input`)** | `thesis_master.tex` |

Generowanie:

```powershell
python scripts/build_thesis_summary.py
python scripts/export_thesis_tables.py
python scripts/export_thesis_master_tex.py
```

---

## Proponowana kolejność pisania

1. **STRESZCZENIE** — na końcu, ale szkic już gotowy  
2. **WSTEP** — problem, cel, struktura  
3. **Literatura** — [LITERATURA.md](LITERATURA.md) (szkic gotowy; dopasuj styl uczelni)  
4. **METODOLOGIA** — przenieś + dopasuj styl uczelni  
5. **Implementacja** — [IMPLEMENTACJA.md](IMPLEMENTACJA.md) (diagramy + moduły); JEPA.md jako plan roboczy  
6. **WYNIKI** — tabele z `.tex`, omówienie  
7. **WNIOSKI** — skrót wkładu i ograniczeń  

---

## Literatura (propozycja wpisów bibliografii)

- Assran et al., Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA), 2023
- Justesen et al., botbowl / Bot Bowl competitions
- MimicBot (arXiv:2108.09478)
- Blood Bowl Living Rulebook / Bot Bowl V rules (kontekst gry)

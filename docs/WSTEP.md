# Wstęp (szkic do pracy)

> Kolejne rozdziały: [LITERATURA.md](LITERATURA.md) · [METODOLOGIA.md](METODOLOGIA.md) · [IMPLEMENTACJA.md](IMPLEMENTACJA.md) · [WYNIKI.md](WYNIKI.md) · [WNIOSKI.md](WNIOSKI.md)

---

## 1.1. Kontekst i motywacja

**Blood Bowl** to gra strategiczna łącząca elementy sportu drużynowego i taktyki walki, z wysoką losowością kości i dużą przestrzenią decyzyjną. Od lat stanowi pole testowe dla systemów AI — zarówno botów regułowych, jak i agentów uczonych maszynowo.

Współczesne środowisko **botbowl** (Bot Bowl V) udostępnia symulator zgodny z zasadami turniejowymi, obserwacje tensory i API do gry bot vs bot. Typowe podejścia uczenia (PPO, A2C) na **pełnej przestrzeni akcji** (~8000+ legalnych akcji na krok) napotykają trudności: rzadkie nagrody, długi horyzont i słaba interpretowalność decyzji.

W tej pracy przyjęto kierunek alternatywny: **decyzja przez formacje drużyny** (układy taktyczne znane z praktyki Blood Bowl) wzbogacona o **model świata** w duchu **I-JEPA** (*Joint-Embedding Predictive Architecture*) — predykcji reprezentacji przyszłego stanu w przestrzeni latent, bez bezpośredniego przewidywania pikseli czy akcji.

---

## 1.2. Problem badawczy

Jak zaprojektować agenta Blood Bowl, który:

1. **Nie** uczy polityki end-to-end na całej przestrzeni akcji,
2. Wykorzystuje **formacje** i heurystyki jako główny mechanizm pozycjonowania,
3. Stosuje **JEPA** wyłącznie do **oceny i wyboru** między kandydatami formacji,
4. Osiąga wyniki **co najmniej porównywalne z botem referencyjnym scripted**, a preferencyjnie lepsze dzięki world modelowi?

Dodatkowo: jak dobrać parametry integracji (np. próg nadpisania heurystyki przez JEPA), aby uniknąć degradacji wyniku?

---

## 1.3. Cel pracy

**Cel główny:** implementacja i ewaluacja agenta `formation-jepa` w botbowl (Bot Bowl V), łączącego formacje drużyny, bota scripted i scorer JEPA.

**Cele szczegółowe:**

| # | Cel |
|---|-----|
| 1 | Zbudować pipeline danych `(obs_t, obs_{t+k})` i wytrenować minimalny model JEPA |
| 2 | Zaimplementować agenta baseline (`formation-baseline`) bez JEPA |
| 3 | Zintegrować JEPA jako tie-breaker wyboru formacji (`formation-jepa`) |
| 4 | Porównać oba warianty z botami **scripted** i **drefsante** |
| 5 | Przeprowadzić ablation (baseline vs JEPA) i analizę parametru δ |

---

## 1.4. Zakres i ograniczenia

**W zakresie pracy:**

- Symulator botbowl, config Bot Bowl V, drużyna `human`;
- Formacje ofensywne/obronne z ekosystemu mimicbot/scripted;
- Self-supervised trening JEPA na nagranych meczach botów;
- Ewaluacja: W/D/L, punkty turniejowe, TD, CAS.

**Poza zakresem (świadomie):**

- Pełne RL (PPO/A2C) na flat action space jako główna ścieżka;
- MimicBot / uczenie na ludzkich replayach FUMBBL (opcjonalna perspektywa);
- Pokonanie najlepszych botów konkursowych (drefsante) — traktowane jako referencja górnej półki, nie minimalny warunek zaliczenia.

---

## 1.5. Metoda (skrót)

Praca ma charakter **projektowo-eksperymentalny**:

1. Projekt architektury agenta (formacje → scorer → akcje scripted).
2. Trening world modelu JEPA (I-JEPA, MSE w latent).
3. Eksperymenty: sweep progu δ, ewaluacja 20 meczy, turniej 4 botów.
4. Analiza wyników i porównanie z baseline bez JEPA.

Szczegóły: [METODOLOGIA.md](METODOLOGIA.md).

---

## 1.6. Struktura pracy

| Rozdział | Tytuł (propozycja) | Źródło w repo |
|----------|-------------------|---------------|
| 1 | Wstęp | ten dokument |
| 2 | Przegląd literatury i botbowl | *(do uzupełnienia — botbowl, MimicBot, I-JEPA, drefsante)* |
| 3 | Metodologia | [METODOLOGIA.md](METODOLOGIA.md) |
| 4 | Implementacja | [JEPA.md](JEPA.md), kod `src/mag_bb/` |
| 5 | Wyniki eksperymentów | [WYNIKI.md](WYNIKI.md) |
| 6 | Wnioski końcowe | [WNIOSKI.md](WNIOSKI.md) |

*Uwaga numeracji:* w szkicach repo metodologia/wyniki/wnioski oznaczone jako §4–§6 — przy scalaniu z rozdziałem literatury i implementacji dostosuj numerację w finalnym dokumencie.

---

## 1.7. Wkład własny (zwiastun)

- Architektura **scripted-first + formacje + selektywny JEPA** z progiem δ.
- Metryka **`score_delta`** — zgodność predykcji JEPA z proxy ruchu formacji vs brak ruchu.
- Reprodukowalny pipeline: `record_jepa_data` → `train_jepa` → `eval_jepa_report` → eksport LaTeX.
- Empiryczne wykazanie przewagi JEPA nad baseline vs scripted (31 vs 25 pkt / 20 meczy).

---

## 1.8. Organizacja repozytorium

```
blood-bowl-jepa/
  docs/           — szkice rozdziałów (WSTEP, METODOLOGIA, WYNIKI, WNIOSKI)
  src/mag_bb/     — agenci, JEPA, ewaluacja
  scripts/        — trening, mecze, raporty
  runs/jepa/      — checkpointy, wykres loss
  runs/eval/      — JSON, tabele .tex
  data/jepa/      — shardy treningowe
```

Szkielet LaTeX z tabelami: `runs/eval/thesis_master.tex` (generowany przez `scripts/export_thesis_master_tex.py`).

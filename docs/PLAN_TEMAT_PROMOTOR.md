# Plan: dopasowanie tematu i zakresu (propozycja promotora)

> **Status:** plan roboczy w repo — **nie** edycja gotowego tekstu pracy (Word/LaTeX).  
> Szkice rozdziałów (`WSTEP.md`, `METODOLOGIA.md`, …) zostają bez zmian do osobnej fazy pisania.

Powiązane: [PRACA.md](PRACA.md) · [JEPA.md](JEPA.md) · [IMPLEMENTACJA.md](IMPLEMENTACJA.md) · [KRONIKA.md](KRONIKA.md)

---

## Proponowany temat (promotor)

**Zastosowanie modeli JEPA do uczenia reprezentacji stanu i wspomagania planowania w grze Blood Bowl**

Zakres (skrót): model JEPA dla FFAI/botbowl; latent; predykcja konsekwencji bez pełnej rekonstrukcji planszy; porównanie z reprezentacją surowego stanu (jakość predykcji, koszt, użyteczność przy dużym rozgałęzieniu); dane z symulacji; eksperymenty redukcji przestrzeni decyzji (makroakcje, grupowanie stanów); wniosek czy JEPA upraszcza decyzje.

---

## Werdykt: czy pasuje do projektu?

**Tak — z doprecyzowaniem:** w implementacji **nie** adresujemy pełnego drzewa ~8117 akcji ani MCTS; **tak** — JEPA w **module formacji** (makroakcje) na tle bota scripted. To celowa redukcja rozgałęzienia, opisana w [IMPLEMENTACJA.md](IMPLEMENTACJA.md) i [JEPA.md](JEPA.md).

---

## Mapowanie promotor → repo

| Element zakresu | W projekcie |
|-----------------|-------------|
| JEPA + trening SSL | `scripts/record_jepa_data.py`, `scripts/train_jepa.py`, `src/mag_bb/jepa/` |
| Predykcja w latent bez rekonstrukcji planszy | `score_delta` w `agents/jepa_scorer.py` |
| Ocena makroakcji | Wybór formacji (baseline `h`, JEPA `j`; hybrid generated vs MB) |
| Dane z symulacji | Shardy `data/jepa/transitions/` |
| Wpływ na decyzję / grę | Turniej RR (PktT), H2H, ablacje — [WYNIKI.md](WYNIKI.md), [KRONIKA.md](KRONIKA.md) |
| Wizualizacja dla promotora | `runs/viz/README.md` (katalog); foldery `hybrid_dref_*`, `hybrid_generated_examples/` |

**Częściowo / później (faza pracy, nie teraz):** tabela kosztu inferencji; clustering latent; formalny akapit w rozdziale metodologii.

**Poza zakresem projektu:** PPO/A2C na flat 8117; pełne drzewo decyzyjne z JEPA w każdym węźle.

---

## Propozycja zdania do uzgodnienia z promotorem

*Eksperymenty planowania dotyczą modułu wyboru formacji (makroakcje) przy stałym szkielecie bota scripted, co stanowi kontrolowaną redukcję rozgałęzienia względem pełnej przestrzeni akcji Bot Bowl V; jakość predykcji oceniana jest na zbiorze par stanów oraz przez wpływ wyboru formacji na wynik meczów w turnieju round-robin.*

Opcjonalny podtytuł pracy: *z zastosowaniem do wyboru formacji w architekturze bota FFAI*.

---

## Co robimy **teraz** (repo)

- Utrzymywać ten plik i [KRONIKA.md](KRONIKA.md) / wyniki eksperymentów.
- Kod + eval + artefakty (np. hybrid, viz).

## Pisanie (stan 2026-10-29)

LaTeX EE-dyplom + **rozdział 2** gotowe; reszta szkielet. Snapshot: [PISANIE.md](PISANIE.md). **Pauza pisania** — wracamy do kodu/eval.

---

## Backlog na fazę pisania (odłożone)

1. Akapit w metodologii: makroakcje vs 8117 akcji.
2. Tabela: val loss + czas `score_delta` × kandydaci.
3. Rozdział wyników: most promotor ↔ RR/H2H/jepa_max + figury formacji (`runs/viz/README.md`).

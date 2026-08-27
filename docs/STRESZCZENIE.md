# Streszczenie (szkic do pracy)

---

## Streszczenie (PL)

Niniejsza praca magisterska dotyczy agenta sztucznej inteligencji do gry **Blood Bowl** w symulatorze **botbowl** (Bot Bowl V). Zamiast uczenia polityki end-to-end na pełnej przestrzeni akcji (~8000+ możliwości na krok) zaproponowano architekturę opartą na **formacjach taktycznych drużyny**, **botcie regułowym scripted** oraz **world modelu JEPA** (Joint-Embedding Predictive Architecture) stosowanym selektywnie przy wyborze układu pozycyjnego.

Model JEPA trenowano metodą self-supervised na parach obserwacji `(obs_t, obs_{t+k})` z nagranych meczów botów. W agencie końcowym JEPA ocenia kandydatów formacji przez miarę `score_delta` — stopień, w jakim przewidywany stan przyszły lepiej odpowiada proxy ruchu formacji niż pozostaniu na miejscu. Nadpisanie heurystycznego wyboru formacji następuje tylko przy wyraźnej przewadze w puli trzech najlepszych wariantów heurystycznych (próg `DELTA_OVERRIDE = 0.020`).

Przeprowadzono eksperymenty obejmujące sweep parametru progu, walidację pairwise na 20 meczach, turnieje round-robin (metryka główna: PktT + SumTD), trening v2, hyperopt (1456 cfg) oraz ścieżkę generatora formacji bez szablonów MimicBot (zamkniętą). Agent **formation-jepa** osiągnął **31:22** vs scripted (wynik pomocniczy pairwise). Agent turniejowy **formation-jepa-tour** (JEPA + gate vs noop) w protokole `tournament_v1` (8g/parę) zajął **1. miejsce** przed jepa, baseline, drefsante i scripted; head-to-head vs drefsante na 50 meczach zakończył się remisem (**71:71**). Screen parametrów gate na 4g okazał się mylący — confirm 20g nie potwierdził poprawy. Hyperopt i v2 nie poprawiły wyniku pairwise 31:22. Wariant **formation-jepa-dref** wykazał wykonalność wygranej vs drefsante, bez stabilnej dominacji.

Wnioski: world model w module formacji poprawia grę w turnieju wieloosobowym względem samego heurystycznego pozycjonowania; parytet z drefsante H2H oraz zależność od protokołu ewaluacji (pairwise vs RR) należy raportować osobno.

**Słowa kluczowe:** Blood Bowl, botbowl, JEPA, formacje taktyczne, world model, agent gry

---

## Abstract (EN)

This master's thesis presents an AI agent for **Blood Bowl** in the **botbowl** simulator (Bot Bowl V). Instead of end-to-end policy learning over the full action space (~8000+ legal actions per step), we propose an architecture based on **team formations**, a **rule-based scripted bot**, and a **JEPA** (Joint-Embedding Predictive Architecture) world model used selectively for formation selection.

JEPA is trained self-supervised on `(obs_t, obs_{t+k})` pairs from recorded bot matches. At decision time, JEPA scores formation candidates via `score_delta` — how well the predicted future latent state aligns with a pathfinding proxy of formation movement versus no movement. The heuristic formation choice is overridden only when JEPA shows a clear advantage among the top three heuristic candidates (threshold `DELTA_OVERRIDE = 0.020`).

Experiments include threshold sweeps, pairwise 20-game evaluation, round-robin tournaments (primary metric: tournament points + sum of TDs), a v2 training pipeline, agent hyperparameter search (1456 configs), and a closed formation-generation path without MimicBot templates. **formation-jepa** scored **31:22** vs scripted (secondary pairwise result). Tournament agent **formation-jepa-tour** (JEPA + noop gate) ranked **1st** in the `tournament_v1` protocol (8 games/pair), ahead of jepa, baseline, drefsante, and scripted; head-to-head vs drefsante over 50 games was a draw (**71:71**). A 4-game gate screen was misleading and failed 20-game confirmation. Neither hyperopt nor v2 improved the 31:22 pairwise result. **formation-jepa-dref** showed win feasibility vs drefsante without stable dominance.

Results show that a world model in an interpretable formation module improves multi-bot tournament play; pairwise vs scripted and H2H parity with drefsante should be reported as separate findings.

**Keywords:** Blood Bowl, botbowl, JEPA, tactical formations, world model, game playing agent

---

## Abstract length note

- PL: ~1900 znaków — skróć/rozwiń do wymagań uczelni (zwykle 1500–2500 znaków).
- EN: mirror PL version; dostosuj do limitu strony tytułowej.

# Rozdział: Wnioski końcowe (szkic do pracy)

> Opiera się na [WYNIKI.md](WYNIKI.md) i [METODOLOGIA.md](METODOLOGIA.md).

---

## 6.1. Realizacja celu pracy

Celem pracy było zaprojektowanie i empiryczna ocena agenta Blood Bowl opartego na **formacjach drużyny** wzbogaconych o **world model JEPA**, działającego w symulatorze botbowl (Bot Bowl V) bez bezpośredniej polityki na pełnej przestrzeni akcji.

Cel **został osiągnięty** w zakresie głównego punktu odniesienia:

- **Turniej RR 20g (#47):** `formation-jepa` **137 PktT (#1)**, `formation-jepa-tour` **128 PktT (#2)** — obie wersje wyprzedzają baseline, drefsante i scripted.
- Agent `formation-jepa` **pokonał bota scripted** w walidacji pairwise 20 meczy (**31 vs 22 pkt**).
- W ablation **JEPA poprawił wynik względem wariantu bez world modelu** (31 vs 25 pkt vs scripted w tej samej próbie).

Cel **częściowo osiągnięty** względem **drefsante**: w turnieju tour vs drefsante H2H **10-1-9** (~remis). Wariant `formation-jepa-dref` uzyskał 1 wygraną w tune; pełna dominacja nad drefsante pozostaje poza zasięgiem.

**Wynik negatywny (#31–#39):** ścieżka `formation-gen` (generowanie formacji od zera zamiast szablonów MimicBot) nie przyniosła poprawy — JEPA na generowanych kandydatach nie wyprzedził templates.

---

## 6.2. Odpowiedzi na pytania badawcze

| Pytanie | Odpowiedź |
|---------|-----------|
| Czy można skutecznie grać Blood Bowl przez wybór formacji zamiast flat RL? | **Tak** — baseline + scripted daje competitive play; z JEPA wynik vs scripted jest wyraźnie lepszy. |
| Czy JEPA (reprezentacja przyszłego stanu) poprawia wybór formacji? | **Tak** — tie-break w top-3 heurystyki z progiem δ=0.020 daje mierzalną przewagę nad baseline. |
| Czy niski val loss MSE gwarantuje lepszą grę? | **Nie** — po retreningu na trudniejszych danych val loss wzrósł (0.076→0.110), a wynik meczowy się poprawił. |
| Czy agent zbliża się do najlepszych botów Bot Bowl V? | **Częściowo** — pokonuje scripted, nie drefsante. |

---

## 6.3. Wkład własny

1. **Architektura decyzyjna** łącząca formacje mimicbot, pełny scripted i selektywny JEPA tie-break (bez mieszania wag heurystyka/JEPA w jednym scorerze — decyzja dyskretna z progiem).
2. **Scorer `score_delta`** — ocena formacji przez zgodność predykcji JEPA z proxy ruchu (3 kroki pathfinding) względem proxy „brak ruchu”.
3. **Pipeline reprodukowalny** — nagranie `(obs_t, obs_{t+k})`, trening z limitami RAM/CPU, ewaluacja, eksport tabel LaTeX (`scripts/`, `runs/eval/`).
4. **Empiryczna analiza progu δ** — wykazanie, że zbyt agresywne nadpisywanie heurystyki (δ=0.010) pogarsza grę.

---

## 6.4. Ograniczenia

- **Mała próba meczowa** — 20 gier na parę; wyniki podatne na wariancję stochastic gry (widać rozjazd między próbami 12 vs 20 meczy).
- **JEPA poza formacjami** — model nie ocenia bloków, podań, fauli; scripted nadal wykonuje „ciężką” taktykę piłkową.
- **Dane treningowe** — dominacja meczy scripted; ograniczona reprezentacja strategii drefsante mimo 80 shardów.
- **Brak uczenia end-to-end** — upper bound ograniczony jakością formacji i scripted, nie pełną optymalizacją polityki.
- **drefsante** — wolny (Java), trudny w długim nagrywaniu; krótkie serie ewaluacji (4 mecze).

---

## 6.5. Kierunki dalszych prac

1. **Więcej danych i fine-tuning** pod trajektorie silnych botów (drefsante, ludzkie replaye FUMBBL).
2. **JEPA w ocenie nie tylko formacji** — np. wybór między wariantami planu scripted.
3. **Metryki ewaluacji gry** oprócz MSE — korelacja `score_delta` z TD, ablation per-formacja.
4. **Dłuższe serie meczy** (50+) i przedziały ufności vs scripted.
5. **Hybrid formations** — połączenie szablonów MimicBot z generowanymi kandydatami w jednej puli.

**Zamknięte / w toku:**
- ~~Hyperopt parametrów agenta~~ — (#29) nie poprawił 31:22
- ~~Tour tuning~~ — (#40–#48) pin offense_only kanoniczny
- ~~formation-gen (solo)~~ — (#31–#39) wynik negatywny; hybrid (#49+) łączy oba źródła
- **Hybrid screen 8g (#51):** #1 PktT, ale gate blokuje 100% ruchów — confirm 20g

---

## 6.6. Podsumowanie jednym akapitem (do streszczenia)

Zaproponowano agenta Blood Bowl łączącego **formacje taktyczne**, **bot regułowy scripted** oraz **world model JEPA** stosowany selektywnie przy wyborze układu drużyny. W symulatorze botbowl agent ten **wygrywa turniej RR** (137 PktT, #1) i **przewyższa bota referencyjnego scripted** w pairwise (31:22), co potwierdza sens użycia reprezentacji przyszłego stanu (I-JEPA) w wąskim, interpretowalnym module decyzyjnym. Wariant turniejowy `formation-jepa-tour` z gate vs noop zajmuje #2 (128 PktT) i jest stabilniejszy w niektórych sytuacjach. Vs drefsante wynik to ~remis H2H (10-1-9). Próby generowania formacji od zera (#31–#39) oraz hyperopt parametrów (#29) nie przyniosły poprawy.

---

## Załączniki techniczne (repozytorium)

| Artefakt | Ścieżka |
|----------|---------|
| Checkpoint JEPA (kanon) | `runs/jepa/v1/baseline_jepa/best.pt` |
| Pin tour (kanon) | `runs/eval/tour_gate_config.json` |
| Turniej 20g (#47) | `runs/eval/tournament_v1_20g_situational.json` |
| Manifest wyników | `runs/eval/thesis_summary.json` |
| Hyperopt agenta | `runs/eval/hyperopt_jepa_agent.json` |
| Tabele LaTeX | `runs/eval/thesis_table_main.tex`, `ablation_ranking.tex` |
| Kod (GitHub) | https://github.com/Simon2833/blood-bowl-jepa |

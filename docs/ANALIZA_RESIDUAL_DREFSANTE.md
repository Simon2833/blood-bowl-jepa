# Analiza: residual moves i przewaga nad drefsante w turniejach

Data: 2026-08-04.  
Kontekst: agent `formation-jepa-tour`, protokół turnieju `tournament_v1` (PktT + SumTD).

---

## 1. Co to są residual moves?

**Residual moves** = ruchy formacji doklejane **na końcu tury**, gdy ScriptedBot już nie ma „właściwej” akcji i chce `END_TURN`.

### Przepływ decyzji

1. Scripted planuje turę: bloki, blitz, biegi z piłką, cage itd.
2. Jeśli coś sensownego znalazł → wykonywany jest **jego** plan (formacja nie wchodzi).
3. Jeśli plan to tylko **`END_TURN`** → kolejka jest czyszczona i agent próbuje **przesunąć 1–2 graczy** bliżej wybranej formacji (`queue_formation_moves`).

Te dodatkowe ruchy „z reszty tury” to właśnie residual moves.

### Po co

Zagospodarować turę, którą scripted i tak by zakończył — ustawić linię / cage / contain.

### Dlaczego bywają groźne

Scripted kończy turę, bo często **nie warto** już nic robić (ryzyko, brak bezpiecznej ścieżki). Residual move może:

- wejść w tackle zone,
- zepsuć ustawienie,
- zmarnować gracza przed dobrą turą przeciwnika.

Dlatego `formation-jepa-tour` ma **gate vs noop** i `offense_only`: residual tylko gdy JEPA uważa, że formacja jest wyraźnie lepsza niż stanie w miejscu (i głównie w ataku).

---

## 2. Co pozwoliło „pokonywać” drefsante w turniejach?

W turniejach „pokonać drefsante” znaczyło głównie **wyżej w rankingu RR (PktT)**, nie zawsze wygrać head-to-head.

- H2H bywa remisem (np. 50 meczy: **71:71**).
- W RR (`tournament_v1`) nasze boty (tour / jepa / baseline) bywały **nad** drefsante w PktT.

### Historyczne tło

W starszym dużym RR (#23, `ablation_big_tuned.json`) ranking był m.in.:

scripted ≫ drefsante ≫ jepa-dref ≫ jepa ≫ baseline.

Późniejszy protokół `tournament_v1` z agentem tour pokazał inną hierarchię: nasze warianty formacji + JEPA potrafią zbierać więcej punktów turniejowych niż drefsante, mimo zbliżonej siły w bezpośrednich meczach.

### Co realnie pomogło

1. **`formation-jepa-tour` + gate vs noop**  
   Ruch formacji tylko gdy JEPA mówi, że układ jest wyraźnie lepszy niż stanie w miejscu.  
   Wcześniej residual moves (gdy scripted kończy `END_TURN`) często **szkodziły** — vs drefsante i w całym polu.

2. **Bezpieczniejsza egzekucja** (`min_path_prob=0.5`)  
   Mniej ryzykownych ścieżek do slotów formacji → mniej „straconych” tur.

3. **`offense_only` (#46–#47)**  
   Formacja tylko w ataku. Na obronie zostaje czysty scripted — mniej głupich przestawień, lepsze PktT w RR (np. tour **128** PktT przy #47, #2 za jepa, ale stabilnie nad drefsante).

4. **Baza: ScriptedBot + szablony MimicBot**  
   To nie nowy silnik od zera. Tour tylko **rzadziej i mądrzej** poprawia końcówkę tury. Ścieżka generatora formacji bez templates **nie** dała przewagi nad drefsante.

### Co nie było kluczem

- Hyperopt / v2 JEPA  
- Generator formacji (v1–v5)  
- Nudges szablonów (#48) — wręcz regresja  
- Sam fakt zmiany metryki na turniej — to tylko pokazało, *gdzie* wygrywacie; nie „magicznie” wzmocniło agenta

### Pin kanoniczny tour (stan po #47/#48)

- `gate_delta = 0.02`
- `min_path_prob = 0.5`
- `offense_only = true`
- `use_nudges = false`

Plik: `runs/eval/tour_gate_config.json` (lokalnie; pin opisany też w kronice / BOTS).

---

## 3. Wniosek w jednym zdaniu

Drefsante w RR przebijacie, bo **przestaliście psuć dobre tury scripted złymi ruchami formacji**, a nie bo nauczyliście się go dominować w każdym meczu. Gate + bezpieczny path + tylko offense = mniej błędów, więcej punktów w turnieju.

---

## 4. Odnośniki w repo

- Kronika: [KRONIKA.md](KRONIKA.md) (#40–#48)
- Boty: [BOTS.md](BOTS.md) (`formation-jepa-tour`)
- Wyniki: [WYNIKI.md](WYNIKI.md) (turnieje `tournament_v1*`)
- Operacje: [OPERACJE.md](OPERACJE.md)

# Rozdział: Przegląd literatury (szkic do pracy)

> Powiązane: [WSTEP.md](WSTEP.md), [METODOLOGIA.md](METODOLOGIA.md), [JEPA.md](JEPA.md)

---

## 2.1. Blood Bowl jako problem AI

Blood Bowl to gra turowa z elementami sportu drużynowego i walki, wysoką **losowością** (rzuty kośćmi) i **ogromną przestrzenią akcji** w każdej turze. Dla agenta AI oznacza to:

- rzadkie nagrody (touchdowny),
- długi horyzont planowania,
- konieczność łączenia pozycjonowania, ryzyka i reguł specjalnych.

W literaturze i społeczności Bot Bowl pojawiają się dwa główne podejścia: **boty regułowe** (heurystyki, formacje, search) oraz **uczenie maszynowe** (imitation learning, RL).

---

## 2.2. Symulator botbowl i konkurs Bot Bowl

**botbowl** (Justesen et al.) to środowisko Python do symulacji Blood Bowl z obserwacjami tensorowymi i API gry bot vs bot. Konkurs **Bot Bowl** (wersje I–V) stanowi standard ewaluacji — boty grają na wspólnym configu (`bot-bowl.json`, `competition_mode`).

W pracy używamy **Bot Bowl V**: pitch 11, roster 16, drużyna `human`, pathfinding włączony.

Obserwacje (orientacyjnie):

| Składnik | Kształt |
|----------|---------|
| `spatial_obs` | (44, 17, 28) — warstwy boiska |
| `non_spatial_obs` | ~115 floatów — kontekst meczu |

Źródło: dokumentacja botbowl, [botbowl](https://njustesen.github.io/botbowl/).

---

## 2.3. Boty referencyjne

### 2.3.1. Scripted / ProcBot (MimicBot)

Bot **scripted** z repozytorium MimicBot (Justesen, 2021) łączy procedury taktyczne z **formacjami** (Wedge, Line, Zone itd.). Jest powszechnie używany jako:

- źródło danych do imitation learning,
- baseline w ewaluacji,
- komponent taktyczny w naszym agencie (`formation-baseline` dziedziczy po ScriptedBot).

Publikacja: [MimicBot — arXiv:2108.09478](https://arxiv.org/abs/2108.09478).

### 2.3.2. drefsante

**drefsante** to bot regułowy w **Javie** (silnik bloodbowl-0.4), zwycięzca Bot Bowl IV/V. Reprezentuje „górną półkę” botów konkursowych — długi horyzont planowania, bez uczenia na datasetach ML. W pracy służy jako **ambitna referencja**, nie jako minimalny warunek sukcesu.

### 2.3.3. MimicBot i RL w botbowl

MimicBot uczy się naśladować scripted (behavioral cloning), później fine-tuning RL. Alternatywą jest **PPO/A2C** na pełnej przestrzeni akcji (~8000+) — w praktyce trudne ze względu na sparse reward i koszt próbkowania.

**Nasze stanowisko:** zamiast flat RL wybieramy **formacje + world model** w wąskim module decyzyjnym — mniejsza przestrzeń, lepsza interpretowalność.

---

## 2.4. Formacje taktyczne w Blood Bowl

Formacje to **predefiniowane układy pozycji** zawodników na boisku (ofensywne: Wedge, Line, Heavy Flank; obronne: Zone, Spread, Chevron). W MimicBot/scripted:

1. Wybierana jest formacja dopasowana do fazy gry.
2. Zawodnicy przypisywani są do slotów.
3. Wykonywane są legalne ruchy w stronę slotów.

Nasz agent rozszerza ten schemat o **ocenę JEPA** przy wyborze formacji, zachowując scripted do akcji piłkowych (bloki, podania, cage).

---

## 2.5. World models i I-JEPA

**World models** uczą się predykcji przyszłych stanów środowiska. W RL klasyczne podejścia (Dreamer, MuZero) łączą model z polityką i nagrodą.

**I-JEPA** (Assran et al., 2023) — *Joint-Embedding Predictive Architecture*:

- przewiduje reprezentację **odległego** stanu w przestrzeni **latent** (nie pikseli),
- trening self-supervised: context encoder + target encoder (EMA) + predictor,
- loss: MSE między `pred_z` a `z_{t+k}`.

Publikacja: [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).

**Motywacja w pracy:** JEPA daje sygnał „czy ta formacja prowadzi do dobrego stanu przyszłego” bez nagród z meczu i bez heada akcji. Używamy go jako **tie-breaker** lub **blend** z heurystyką — nie jako end-to-end policy.

---

## 2.6. Powiązane prace — porównanie podejść

| Podejście | Reprezentacja decyzji | Uczenie | Interpretowalność |
|-----------|----------------------|---------|-------------------|
| Scripted / drefsante | reguły + formacje | brak ML | wysoka |
| MimicBot | polityka akcji | IL + RL | niska |
| PPO/A2C botbowl | flat akcje | RL | niska |
| **Nasze (formacje + JEPA)** | wybór formacji | SSL world model + heurystyka | średnia–wysoka |

---

## 2.7. Luka badawcza i pozycja pracy

1. Brak w botbowl powszechnego agenta łączącego **formacje** z **world modelem** w latent (bez flat RL).
2. JEPA nie był dotąd stosowany do oceny **układów taktycznych** w grach planszowych o takiej złożoności.
3. Otwarte pytanie: czy **niski val loss MSE** w JEPA koreluje z siłą gry — nasze wyniki sugerują **nie** (fine-tune na drefsante podniósł loss, poprawił pojedyncze mecze vs drefsante).

Praca wypełnia lukę implementacją i ewaluacją empiryczną w Bot Bowl V.

---

## 2.8. Bibliografia (propozycja)

1. Assran M. et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, I-JEPA, 2023.
2. Justesen N. et al., *MimicBot*, arXiv:2108.09478, 2021.
3. Justesen N. et al., botbowl / Bot Bowl competition materials.
4. Blood Bowl Living Rulebook / Bot Bowl V rules (kontekst gry).
5. (opcjonalnie) Ha & Schmidhuber, World Models; Hafner et al., Dreamer — tło world models w RL.

*Uzupełnij formatem wymaganym przez uczelnię (BibTeX / ISO).*

---

## Powiązane pliki implementacji

| Temat | Repo |
|-------|------|
| Formacje | `external/mimicbot-src/mimicbot/default_formations.py` |
| Scripted | `external/mimicbot-src/mimicbot/scripted_bot.py` |
| JEPA | `src/mag_bb/jepa/` |
| Agenci | `src/mag_bb/agents/` |

# Rozdział 2 — przegląd literatury

**Tekst kanoniczny (LaTeX):** `dyplom/tekst/literatura.tex`  
**BibTeX:** `dyplom/magisterka.bib`

Szkic poniżej jest mapą rozdziału; nie duplikuje pełnych akapitów.

## Struktura

| § | Tytuł | Źródła |
|---|--------|--------|
| 2.1 | Blood Bowl jako problem AI | Justesen CoG 2019 (rozgałęzienie ~10⁵⁰ / GrodBot ~10⁵¹), MimicBot (rzadka nagroda) |
| 2.2 | Taktyka ludzka i formacje | FUMBBL Strategy, Taoch, 1000 Losses, Art of Blocking → makroakcje |
| 2.3 | botbowl i Bot Bowl I–V | Justesen 2019, docs konkursu, drefsante IV/V |
| 2.4 | Boty referencyjne | GrodBot, MiniGrod (literatura, nie eval); scripted/MimicBot; drefsante; **Krząstek 2026** (MCTS+NN, koszt inferencji) |
| 2.5 | World models i I-JEPA | Ha & Schmidhuber 2018; Assran et al. ICCV 2023 |
| 2.6 | Porównanie | tabela redukcji przestrzeni |
| 2.7 | Luka | formacje + JEPA poza pętlą searchu; bez grupowania latent |

## Świadomie poza rozdziałem

- Podręcznik Minimax / DQN / ewolucji (jest u Krząstka).
- Port GrodBota/MiniGroda do botbowl.
- Traktowanie poradników FUMBBL jako publikacji SI.

## Powiązane pliki

| Temat | Repo |
|-------|------|
| Formacje | `external/mimicbot-src/mimicbot/default_formations.py` |
| Scripted | `external/mimicbot-src/mimicbot/scripted_bot.py` |
| GrodBot (notatka) | `external/grodbot/README.md` |
| drefsante | `external/drefsante/` |
| JEPA | `src/mag_bb/jepa/` |

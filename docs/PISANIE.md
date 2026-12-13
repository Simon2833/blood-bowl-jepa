# Pisanie pracy — stan i plan

Etap spisu treści (2026-11-22): PDF `dyplom/magisterka_spis_tresci.pdf`. To poprzedni dokument (okładka, streszczenie, przegląd stanu wiedzy, bibliografia) plus proponowany spis treści. Rozdziały 1 oraz 3–6 nie wchodzą do PDF.

> Snapshot fazy LaTeX. **Kod / eval wraca do priorytetu** (patrz [`.cursor/rules/project.mdc`](../.cursor/rules/project.mdc)).  
> Mapa rozdziałów: [PRACA.md](PRACA.md) · temat vs USOS: [PLAN_TEMAT_PROMOTOR.md](PLAN_TEMAT_PROMOTOR.md) · Kronika: [KRONIKA.md](KRONIKA.md)

**Kiedy wrócić do pisania:** po uzgodnieniu z użytkownikiem; nie mieszać z eval/hybrid w tej samej sesji.

---

## Stan (co jest zrobione)

### Szablon i metadane

| Element | Gdzie | Status |
|---------|--------|--------|
| Szablon PW EE | [SP5LMA/EE-dyplom](https://github.com/SP5LMA/EE-dyplom) sklonowany w `dyplom/` | działa XeLaTeX + biber |
| PDF przeglądu | `dyplom/przegląd_stanu_wiedzy_szymon_gruszecki.pdf` | poprzedni etap, skład spisu go nie rusza |
| Strona tytułowa | `dyplom/magisterka.tex` | Gruszecki Szymon, album **342270**, promotor **dr inż. Krzysztof Hryniów**, EE / Informatyka stosowana / Informatyka w biznesie |
| Instytut | `\instytut{Instytut Automatyki i Informatyki Stosowanej}` | **potwierdzić u opiekuna** |
| Data obrony | `\date{2027}` / `\longdate{2027-06-30}` | placeholder |
| Zakres z USOS | `dyplom/ZAKRES_TEMATU.md` | skopiowany z systemu |
| Klasa `EE-dyplom.cls` | jak upstream + opcjonalne `xltxtra` | **nie** grzebać w `\makeatletter` (psuło okładkę) |
| Font Source Sans | `dyplom/_vendor/` + `scripts/setup_miktex_repo.ps1` | omija zepsute repo MiKTeX |

### Rozdziały

| Rozdział | LaTeX | Status |
|----------|--------|--------|
| Front matter | `magisterka.tex` | okładka + streszczenie PL/EN (szkic) + proponowany spis (`tekst/spis_proponowany.tex`) |
| 1. Wstęp | `dyplom/tekst/wstep.tex` | tylko nagłówki, poza PDF |
| **2. Literatura** | `dyplom/tekst/literatura.tex` | **napisany** (linia: rozgałęzienie → boty → JEPA; tabela porównawcza; Krząstek) |
| 3–6 | `metodologia.tex` … `wnioski.tex` | puste `\section`, poza PDF |
| Bibliografia | `dyplom/magisterka.bib` | cytowania z rozdz. 2 (Justesen, MimicBot, I-JEPA, Krząstek, drefsante, Grod/MiniGrod, FUMBBL) + EE-dyplom |
| Skróty | `dyplom/tekst/skroty.tex` | ręczna lista (bez `makeglossaries` / Perl) |

**Nie wrzucać** `EE-dyplom.bib` (Maxwell itd.) ani `\nocite{*}` — psuje bibliografię.

Szkice merytoryczne nadal w `docs/WSTEP.md`, `METODOLOGIA.md`, `IMPLEMENTACJA.md`, `WYNIKI.md`, `WNIOSKI.md`. Do PDF wszedł pełny rozdział przeglądu. Plan pracy jest listą tytułów w `tekst/spis_proponowany.tex`, bez tekstu pozostałych rozdziałów.

Skład bieżącego PDF: `.\scripts\build_dyplom_template.ps1 -Magisterka` → `dyplom/magisterka.pdf` oraz kopia `dyplom/magisterka_spis_tresci.pdf`.

---

## Materiał od promotora (już wpleciony w rozdz. 2)

| Źródło | Rola w tekście |
|--------|----------------|
| GrodBot, MiniGrod | literatura / linia Bot Bowl I; **nie** eval (poza botbowl) |
| MimicBot (paper + GitLab) | scripted, formacje, IL+RL |
| drefsante (blog) | referencja górnej półki |
| Krząstek 2026 | ta sama katedra; MCTS+NN za droga → argument za JEPA poza searchiem |
| FUMBBL / NAF / 1000 Losses | pół strony: formacja = makroakcja, nie paper SI |

Nie szukać szeroko Minimax/DQN/ewolucji (jest u Krząstka). Nie portować GrodBota.

---

## Najbliższy plan pisania (gdy wrócimy)

Kolejność — **nie** skakać do wyników przed wstępem:

1. **Rozdział 1 (wstęp)** — przenieść `docs/WSTEP.md`; cel = JEPA do wyboru formacji, nie „wygrać Bot Bowl”; 1 akapit vs Krząstek (inna redukcja rozgałęzienia).
2. **Streszczenie** — skrócić/zsynchronizować z faktycznym rozdz. 2+1 (limit 1 strona).
3. **Rozdział 3 metodologia** — `docs/METODOLOGIA.md` → LaTeX; makroakcje vs ~8117; `score_delta`; protokoły eval (pairwise / RR / H2H) **osobno**.
4. **Rozdział 4 implementacja** — `IMPLEMENTACJA.md` + `JEPA.md`; bez dumpowania całego repo.
5. **Rozdział 5 wyniki** — tylko liczby z `runs/eval/` + [KRONIKA.md](KRONIKA.md); tour kanoniczny; hybrid z wariancją #59/#60, nie jako pin.
6. **Rozdział 6 wnioski** — `WNIOSKI.md`.
7. Dopiąć `\instytut`, `\longdate`, ewentualnie spis rysunków gdy będą figury formacji (`export/hybrid_vs_drefsante/`).

**Nie w tej fazie:** nowy przegląd literatury; clustering latent (zakres USOS: zrobione makroakcje).

---

## Wizualizacje (gdy będą figury do pracy)

- Wzorzec layoutu PNG: `export/hybrid_vs_drefsante/example_02.png` (czysty matplotlib).
- Przywracanie z zipa: `python scripts/sync_export_from_zip.py` — **bez** `fix_hybrid_png_header` / repaint (nakłada tekst).
- Agent turniejowy na produkcję: nadal **`formation-jepa-tour`**, nie hybrid.

---

## Kompilacja

```powershell
.\scripts\setup_miktex_repo.ps1          # raz, gdy brak pakietów
.\scripts\build_dyplom_template.ps1 -Magisterka
```

PDF: `dyplom/magisterka.pdf` (wynik składu) oraz kopia `dyplom/magisterka_spis_tresci.pdf`. Poprzedni etap: `dyplom/przegląd_stanu_wiedzy_szymon_gruszecki.pdf`.

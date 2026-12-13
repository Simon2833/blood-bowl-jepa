# Dokumentacja

Indeks dokumentów projektu (Blood Bowl, formacje, JEPA).

| Dokument | Opis |
|----------|------|
| [PRACA.md](PRACA.md) | Mapa rozdziałów pracy i artefaktów |
| [KRONIKA.md](KRONIKA.md) | Chronologia eksperymentów (#1–#284) |
| [OPERACJE.md](OPERACJE.md) | Pipeline, boty, checkpointy, komendy |
| [WYNIKI.md](WYNIKI.md) | Szkic rozdziału wyników |
| [BOTS.md](BOTS.md) | Boty referencyjne i własne |
| [METODOLOGIA.md](METODOLOGIA.md) | Protokół eksperymentów |
| [IMPLEMENTACJA.md](IMPLEMENTACJA.md) | Moduły i architektura |
| [JEPA.md](JEPA.md) | Plan techniczny JEPA |
| [WNIOSKI.md](WNIOSKI.md) | Szkic wniosków |

### Stan (skrót)

- Metryka główna: turniej RR (`scripts/eval_tournament.py`)
- Agent turniejowy: `formation-jepa-tour` (gate=0.02, path=0.5, offense_only)
- Czyste rankingi: #87 (drefsante 206, tour 94) i #279 (drefsante 260, spatial-zone 154, tour 84, ostatni). Tabela #47 jest nieważna (#76, #85).
- Hybrid (#59–#60) i role (#282–#284) zamknięte, bez promocji. Pin zostaje tour, bo próg 0,6 / 1,2 z drefsante nie padł.

Szczegóły: [../PROJEKT.md](../PROJEKT.md)

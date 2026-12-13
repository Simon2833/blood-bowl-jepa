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
- Wynik #47: jepa 137 PktT (#1), tour 128 PktT (#2). To confirm pinu.
- Hybrid `exec_split_33` (#59–#60) i `formation-jepa-roles` (#282–#284) są zamknięte i bez promocji. Pin zostaje tour.

Szczegóły: [../PROJEKT.md](../PROJEKT.md)

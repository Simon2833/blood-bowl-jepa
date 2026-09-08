# Dokumentacja

Indeks dokumentów projektu (Blood Bowl, formacje, JEPA).

| Dokument | Opis |
|----------|------|
| [PRACA.md](PRACA.md) | Mapa rozdziałów pracy i artefaktów |
| [KRONIKA.md](KRONIKA.md) | Chronologia eksperymentów (#1–#56) |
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
- Wynik #47: jepa 137 PktT (#1), tour 128 PktT (#2)
- Hybrid (#49–#57): gate_neg05 confirm 50g — hybrid **#2 PktT 298**, wyprzedza tour; agent turniejowy bez zmian

Szczegóły: [../PROJEKT.md](../PROJEKT.md)

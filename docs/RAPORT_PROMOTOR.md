# Brief na spotkanie (2026-11-17)

Do mówienia. To nie jest rozdział pracy. Liczby biorę z kroniki i z `runs/eval/standings_20g.json`.

---

## Trzy zdania na otwarcie

Bot to plan scripted plus jedna formacja, i tylko wtedy, gdy ten plan sam schodzi z tury. Ocena JEPA miała wybierać formację bliższą przyszłemu punktowi. Po pomiarze ta ocena nie widzi kolumny piłki, a po naprawie liczenia meczów drefsante zostaje z dużym zapasem.

---

## Jak model działa

Trening v1 jest w stylu I-JEPA. Enkoder kontekstu, predictor i enkoder celu z EMA. Strata to MSE między predykcją a reprezentacją stanu za kilka kroków. Na końcu enkodera siedzi `AdaptiveAvgPool2d(1×1)`, więc cała plansza schodzi do jednego wektora 256.

Decyzja w meczu nazywa się `score_delta`. Bierzemy zgodność predykcji ze stanem po formacji i odejmujemy zgodność ze staniem w miejscu. Formacja wchodzi, gdy ta różnica bije stanie o bramkę 0.02, ścieżka ma szansę co najmniej 0.5 i jesteśmy w ataku. Pin turniejowy to `formation-jepa-tour` z tymi trzema liczbami. Checkpoint to `runs/jepa/v1/baseline_jepa/best.pt`.

Slot jest wąski. Scripted układa cały plan tury. JEPA dostaje ruch dopiero, gdy na końcu planu zostaje samo `END_TURN`.

---

## Czemu ocena modelu nie jest liczbą punktów

`score_delta` to zgodność dwóch wektorów latentnych. To nie jest liczba touchdownów i nie jest szansa punktu.

Sonda na zamrożonym v1, 1521 klatek (#102). Z wektora 256 da się odczytać kolumnę piłki z R² 0.30 (MAE 2.29). Z mapy przed pulą, ten sam odczyt ma R² 0.76 (MAE 1.32). Pula wyrzuca miejsce piłki.

Drugi pomiar (#103). Na klatkach, gdzie piłka stoi, przesunięcie jej o 4 kolumny daje lukę alignmentu 0. Predykcja się nie rusza, więc `score_delta` tego przesunięcia nie szereguje.

Stąd kolejne głowy. Mała sieć od zera, uczona na parach „zostań / piłka przesunięta”, ma kierunek 100% i R² 0.9999 na zbiorze trzymającym. W meczu ten odczyt wziął 0 akcji na 206, bo haczyk siedzi po ruchu scripted, a scripted piłkę już ruszył. Głowa na zamrożonym enkoderze v1 zeszła poniżej progu (R² ujemne, kierunek 11.5%). Kanały współrzędnych dały R² 0.60 i kierunek 50%, próg był 70%.

Spatial JEPA jest osobnym modelem, bez puli. Konwolucje zostają na każdym polu, a głowa czyta kolumnę z mapy. Przesunięcie piłki o 4 pola rusza odczyt o około 2.5 kolumny. Champion self-play to generacja g72. Ten odczyt nasyca się przy dalekim ruchu naszej piłki, więc wybór maksimum kolumny jest wyborem najdłuższego dojścia. Zasłona na ich nosicielu, która naszej piłki nie rusza, daje co najwyżej 0.33 przy bramce 0.5 i w czterech grach weszła 0 razy na 185 wywołań. Model rankuje kolumnę naszej piłki. Zagrożenia ich nosicielem ten odczyt nie widzi.

---

## Błąd tablicy, osobno od modelu

Przez kilka serii tablica kłamała. Świeża instancja drefsante podmieniała każdego bota (#85): dekorator kontekstu wisiał na złej funkcji, więc obiekt był zawsze prawdziwy i obie strony meczu były drefsante. Serie #79–#84, w tym nocne „prawie remisy” i wygrane z drefsante, są nieważne.

Drugi błąd liczenia (#89). Stary `run_matchup` odwracał wygrane i porażki na nieparzystych meczach. Z pasa samych porażek wychodziła seria bliska remisu.

Liczby z tamtych serii są unieważnione: 71:71, 152:134, g30 przy TD 0.95:0.94. Po zdjęciu błędu pierwszy czysty ranking (#87, 20 meczów na parę) wygląda tak. Drefsante 206 punktów i 134 TD. Formation-baseline 96 / 65. Pin 94 / 58. Formation-jepa 81 / 58. Scripted 73 / 44. Pin z drefsante: 1-1-18, TD 0.15 do 1.45. Tę linię zostawiam jako kanon H2H.

---

## Co przetestowano

Próg, od którego formacja w ogóle może wejść. Sweep delty, potem pin 0.02 / 0.5 / tylko atak. Hyperopt agenta, 1456 konfiguracji po 8 gier i top 15 po 20, żadna nie przebiła pomocniczego 31:22 formation-jepa kontra scripted. Trening v2 był słabszy od v1. Dwa finetune v1 rozjechały się po pierwszej epoce.

Formacje i hybrid. Hybrid raz był pierwszy w większym RR (341 punktów), raz trzeci (284). Wariancja jest za duża, żeby go przypiąć.

Dokładki do planu scripted, wszystkie zdjęte z pinu. Podanie, faul, blitz ich nosiciela, wejście w kontakt, ściana w obronie, szeroki bieg, tryb defsoft. Defsoft wygrywa paczkę pythona i z drefsante zostaje przy 0.30:1.85 oraz 0.15:1.80.

Odczyt spatial i self-play do g72, bez drefsante w pętli, enkoder zamrożony. Sam odczyt formacji na g72 nie bije pinu ani scripted. Wyjście nosiciela ze strefy, gdy plan nie rusza piłki, a blok w znacznika zostaje, bije pythona. Ze scripted 1.20:0.60 (41:14), z pinem 1.25:0.75 (37:16). Z drefsante ta sama wersja ma 0.10:1.85.

Po tabeli z 9 listopada doszły dwa ruchy obronne i oba są zdjęte. Blitz ich nosiciela poniżej progu scripted 1.25 ma prawie pustą ścieżkę: 6 wejść na 744 wywołania ze scripted i 11 na 635 z drefsante, wynik 0.25:1.80. Blok, gdy już stoimy obok, wchodzi (53 i 18 razy) i ze scripted jest słabszy niż samo wyjście ze strefy (35:20 wobec 41:14). Z drefsante 0.40:1.80, zero wygranych.

Próg, przy którym zmieniłbym pin, nie padł ani razu. Dwie zgodne dwudziestki, nasze TD co najmniej 0.6 i TD drefsante co najwyżej 1.2.

---

## Gdzie stoimy

Round-robin z 9 listopada. Sześć botów, 20 meczów na parę, 100 meczów na bota. `spatial-zone` to g72 z wyjściem ze strefy. Pin to `formation-jepa-tour`.

| Miejsce | Bot | Punkty | Suma TD | W-D-L |
|---------|-----|--------|---------|-------|
| 1 | drefsante | 260 | 173 | 82-14-4 |
| 2 | spatial-zone | 154 | 95 | 43-25-32 |
| 3 | formation-jepa | 115 | 69 | 30-25-45 |
| 4 | formation-baseline | 109 | 59 | 26-31-43 |
| 5 | scripted | 105 | 64 | 26-27-47 |
| 6 | formation-jepa-tour | 84 | 50 | 20-24-56 |

Z drefsante w tej samej tabeli, nasze TD do ich TD. Scripted 0.30:1.85. Formation-baseline 0.15:1.65. Formation-jepa 0.20:1.50. Pin 0.05:1.65 (0-2-18). Spatial-zone 0.30:2.00 (1-2-17). Seria pinu jest tu zimniejsza niż kanon #87 (0.15:1.45). Zostawiam #87.

Spatial wygrywa paczkę pythona, bo przy naszej piłce wychodzi ze strefy. Drefsante i tak bierze turniej: przy ich piłce zostaje plan scripted, a odczyt kolumny tego nie widzi.

---

## Zdanie na koniec

JEPA w tym slocie poprawia wybór wśród botów pythona, gdy widzi własną piłkę. Drefsante wygrywa turniej, bo przy ich piłce gra scripted. Pin zostaje `formation-jepa-tour`.

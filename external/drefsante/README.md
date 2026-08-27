# drefsante (Drefsante_AI v0.4)

Pliki pobrane z [bloga autora](https://drefsante.blogspot.com/2022/07/vo4-is-released.html) (Google Drive: `Drefsante_AI.zip`).

```
external/drefsante/
  bloodbowl-0.4.jar
  drefsante_bot.py
  drefsante_bot.cfg   # generowany przez setup
  tmp/                # pliki tymczasowe Javy
```

## Setup

```powershell
winget install EclipseAdoptium.Temurin.17.JDK   # jesli brak java
pip install pyjnius
python scripts/setup_drefsante.py
python scripts/check_bots.py
python scripts/play_match.py drefsante random --games 2
```

Bot rejestruje się jako `Drefsante_AI_v.0.4` (alias: `drefsante`).

## Uwagi

- Wolniejszy niż boty Python; pierwsze tury trwają dłużej (JVM + JNI).
- Wymaga JDK 11+ (`java` w PATH lub w `Program Files/Eclipse Adoptium`).

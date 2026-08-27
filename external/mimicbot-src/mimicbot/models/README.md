# Wagi MimicBot (PyTorch)

Plik `mimicbot.pt` nie jest w repo GitLab.

Wygeneruj lokalnie:

```powershell
python scripts/setup_mimicbot.py
```

Domyślnie: 20+20 meczy od `scripted`, 30 epok BC. Szybszy test:

```powershell
python scripts/setup_mimicbot.py --scripted-games 6 --random-games 6 --epochs 5
```

Po treningu:

```powershell
python scripts/play_match.py mimicbot random --games 2
```

Do analizy kodu bez wag uzyj **scripted** (ten sam repo, dziala od razu).

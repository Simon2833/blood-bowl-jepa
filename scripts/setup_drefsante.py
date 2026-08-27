"""Konfiguracja drefsante: cfg, tmp, Java, pyjnius."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DREF_DIR = ROOT / "external" / "drefsante"
JAR = DREF_DIR / "bloodbowl-0.4.jar"
WRAPPER = DREF_DIR / "drefsante_bot.py"
CFG = DREF_DIR / "drefsante_bot.cfg"
TMP = DREF_DIR / "tmp"


def _find_java() -> Path | None:
    found = shutil.which("java")
    if found:
        return Path(found)
    for base in (
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\Java"),
        Path(r"C:\Program Files\Microsoft"),
    ):
        if not base.is_dir():
            continue
        for exe in base.rglob("java.exe"):
            if "bin" in exe.parts:
                return exe
    return None


def write_cfg() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    jar = JAR.resolve().as_posix()
    tmp = TMP.resolve().as_posix()
    CFG.write_text(
        f"[setup]\n"
        f"temporaryFolder = {tmp}/\n"
        f"jarPathName = {jar}\n",
        encoding="utf-8",
    )
    print(f"Zapisano {CFG}")


def ensure_files() -> bool:
    missing = [p.name for p in (JAR, WRAPPER) if not p.is_file()]
    if missing:
        print("Brak plikow:", ", ".join(missing))
        print("Pobierz Drefsante_AI.zip z https://drefsante.blogspot.com/2022/07/vo4-is-released.html")
        print(f"i rozpakuj do {DREF_DIR}")
        return False
    return True


def ensure_pyjnius() -> None:
    import importlib.util

    if importlib.util.find_spec("jnius") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyjnius"])


def check_java() -> bool:
    java = _find_java()
    if java is None:
        print("Brak Java w PATH. Zainstaluj JDK 11+ (np. winget install EclipseAdoptium.Temurin.17.JDK)")
        return False
    out = subprocess.run([str(java), "-version"], capture_output=True, text=True)
    print(out.stderr.strip() or out.stdout.strip())
    return True


def smoke_test() -> bool:
    sys.path.insert(0, str(ROOT / "src"))
    from mag_bb.bots.loaders import load_drefsante  # noqa: WPS433
    import botbowl

    load_drefsante()
    names = [n for n in botbowl.list_bots() if "drefsante" in n.lower()]
    if not names:
        print("Bot nie zarejestrowany w botbowl")
        return False
    print("Zarejestrowany:", ", ".join(names))
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-test", action="store_true")
    args = p.parse_args()

    if not ensure_files():
        return 1

    write_cfg()
    ensure_pyjnius()

    if not check_java():
        return 1

    if args.skip_test:
        return 0

    return 0 if smoke_test() else 1


if __name__ == "__main__":
    raise SystemExit(main())

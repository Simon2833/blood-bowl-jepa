"""Rejestr botow — wbudowane + external/."""
from __future__ import annotations

import shutil
from pathlib import Path

import botbowl
from botbowl.core.model import Agent

from mag_bb.bots.loaders import (
    DREF_DIR,
    MIMICBOT_DIR,
    load_drefsante,
    load_formation_baseline,
    load_formation_conservative,
    load_formation_gen,
    load_formation_gen_jepa,
    load_formation_hybrid_jepa,
    load_formation_hybrid_template_jepa,
    load_formation_jepa,
    load_formation_jepa_dref,
    load_formation_jepa_tour,
    load_formation_jepa_roles,
    load_mimicbot,
    load_jepa_decide,
    load_prob_ev,
    load_two_ply,
    load_scripted,
)

ROOT = Path(__file__).resolve().parents[3]
EXTERNAL = ROOT / "external"

BOT_ALIASES = {
    "random": "random",
    "scripted": "scripted",
    "scripteddke": "scripteddke",
    "mimicbot": "mimicbot",
    "drefsante": "drefsante",
    "formation-baseline": "formation-baseline",
    "formationbaseline": "formation-baseline",
    "formation-jepa": "formation-jepa",
    "formationjepa": "formation-jepa",
    "formation-jepa-tour": "formation-jepa-tour",
    "formationjepatour": "formation-jepa-tour",
    "formation-jepa-roles": "formation-jepa-roles",
    "formationjeparoles": "formation-jepa-roles",
    "formation-jepa-dref": "formation-jepa-dref",
    "formationjepadref": "formation-jepa-dref",
    "formation-gen": "formation-gen",
    "formationgen": "formation-gen",
    "formation-gen-jepa": "formation-gen-jepa",
    "formationgenjepa": "formation-gen-jepa",
    "formation-hybrid-jepa": "formation-hybrid-jepa",
    "formationhybridjepa": "formation-hybrid-jepa",
    "formation-hybrid-template-jepa": "formation-hybrid-template-jepa",
    "formationhybridtemplatejepa": "formation-hybrid-template-jepa",
    "formation-conservative": "formation-conservative",
    "formationconservative": "formation-conservative",
    "prob-ev": "prob-ev",
    "probev": "prob-ev",
    "jepa-decide": "jepa-decide",
    "jepadecide": "jepa-decide",
    "two-ply": "two-ply",
    "twoply": "two-ply",
}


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


def _java_ok() -> tuple[bool, str]:
    java = _find_java()
    if java is None:
        return False, "brak java w PATH (JDK 11+; python scripts/setup_drefsante.py)"
    return True, f"java OK ({java.parent})"


def _dir_has(path: Path, *names: str) -> bool:
    return path.is_dir() and any((path / n).exists() for n in names)


def _resolve_id(bot_id: str) -> str:
    return BOT_ALIASES.get(bot_id.lower(), bot_id.lower())


def list_bot_ids() -> list[str]:
    register_all()
    return sorted(botbowl.list_bots())


def bot_status(bot_id: str) -> str:
    bot_id = bot_id.lower()
    if bot_id == "random":
        return "gotowy (botbowl)"
    if bot_id in ("scripted", "scripteddke"):
        if not _dir_has(MIMICBOT_DIR, "scripted_bot.py"):
            return "brak mimicbot-src/mimicbot/scripted_bot.py"
        return "gotowy (ProcBot + formacje)"
    if bot_id == "mimicbot":
        weights = MIMICBOT_DIR / "models" / "mimicbot.pt"
        if not weights.is_file():
            return f"brak wag - python scripts/setup_mimicbot.py"
        return "gotowy (PyTorch BC)"
    if bot_id == "drefsante":
        jar = DREF_DIR / "bloodbowl-0.4.jar"
        wrapper = DREF_DIR / "drefsante_bot.py"
        if not jar.is_file() or not wrapper.is_file():
            return "brak plikow - python scripts/setup_drefsante.py"
        ok, msg = _java_ok()
        return msg if ok else msg
    if bot_id in ("formation-baseline", "formationbaseline"):
        return "gotowy (formacje + heurystyka)"
    if bot_id in ("formation-gen", "formationgen"):
        return "gotowy (gen formacje tryb B: score→scripted path)"
    if bot_id in ("formation-gen-jepa", "formationgenjepa"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (gen+JEPA tryb B, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-jepa", "formationjepa"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (formacje + JEPA, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-jepa-tour", "formationjepatour"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (JEPA tour/gate, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-jepa-roles", "formationjeparoles"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (JEPA tour + role, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-jepa-dref", "formationjepadref"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="best")
            return f"gotowy (JEPA blend/dref, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-hybrid-jepa", "formationhybridjepa"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (hybrid JEPA, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-hybrid-template-jepa", "formationhybridtemplatejepa"):
        try:
            from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

            ckpt = resolve_jepa_checkpoint(pin="scripted")
            return f"gotowy (hybrid template-only JEPA, {ckpt.parent.name})"
        except FileNotFoundError as e:
            return str(e)
    if bot_id in ("formation-conservative", "formationconservative"):
        return "gotowy (skip residual, offense_only, bez JEPA)"
    if bot_id in ("prob-ev", "probev"):
        return "gotowy (polityka prawdopodobieństw, bez JEPA)"
    if bot_id in ("jepa-decide", "jepadecide"):
        return "gotowy (JEPA wartości tury wybiera akcję, margin.pt)"
    if bot_id in ("two-ply", "twoply"):
        return "gotowy (dwa kroki: sukces minus punkt za oddanie piłki)"
    register_all()
    resolved = _resolve_id(bot_id)
    for name in botbowl.list_bots():
        if name.lower() == resolved.lower():
            return f"gotowy (zarejestrowany wariant, {name})"
    return "nieznany bot"


def register_all() -> None:
    import botbowl.ai.bots  # noqa: F401

    try:
        load_formation_jepa()
    except Exception:
        pass
    try:
        load_formation_jepa_tour()
    except Exception:
        pass
    try:
        load_formation_jepa_roles()
    except Exception:
        pass
    try:
        load_formation_jepa_dref()
    except Exception:
        pass
    try:
        load_formation_baseline()
    except Exception:
        pass
    try:
        load_formation_gen()
    except Exception:
        pass
    try:
        load_formation_gen_jepa()
    except Exception:
        pass
    try:
        load_formation_hybrid_jepa()
    except Exception:
        pass
    try:
        load_formation_hybrid_template_jepa()
    except Exception:
        pass
    try:
        load_formation_conservative()
    except Exception:
        pass
    try:
        load_scripted()
    except Exception:
        pass
    try:
        load_prob_ev()
    except Exception:
        pass
    try:
        load_jepa_decide()
    except Exception:
        pass
    try:
        load_two_ply()
    except Exception:
        pass
    weights = MIMICBOT_DIR / "models" / "mimicbot.pt"
    if weights.is_file():
        try:
            load_mimicbot(weights)
        except Exception:
            pass
    jar = DREF_DIR / "bloodbowl-0.4.jar"
    wrapper = DREF_DIR / "drefsante_bot.py"
    if jar.is_file() and wrapper.is_file() and _java_ok()[0]:
        try:
            load_drefsante()
        except Exception:
            pass


def make_bot(bot_id: str) -> Agent:
    bot_id = _resolve_id(bot_id)
    st = bot_status(bot_id)
    if not any(x in st for x in ("gotowy", "java OK")):
        raise ValueError(f"Bot '{bot_id}' niedostepny: {st}")

    if bot_id == "random":
        register_all()
        return botbowl.make_bot("random")
    if bot_id in ("scripted", "scripteddke"):
        load_scripted()
        key = "scripted" if "scripted" in botbowl.list_bots() else "scripteddke"
        return botbowl.make_bot(key)
    if bot_id == "mimicbot":
        load_mimicbot()
        return botbowl.make_bot("mimicbot")
    if bot_id == "drefsante":
        load_drefsante()
        for name in botbowl.list_bots():
            if "drefsante" in name.lower():
                return botbowl.make_bot(name)
        raise RuntimeError(st)
    if bot_id == "formation-baseline":
        load_formation_baseline()
        return botbowl.make_bot("formation-baseline")
    if bot_id == "formation-gen":
        load_formation_gen()
        return botbowl.make_bot("formation-gen")
    if bot_id == "formation-gen-jepa":
        load_formation_gen_jepa()
        return botbowl.make_bot("formation-gen-jepa")
    if bot_id == "formation-jepa":
        load_formation_jepa()
        return botbowl.make_bot("formation-jepa")
    if bot_id == "formation-jepa-tour":
        load_formation_jepa_tour()
        return botbowl.make_bot("formation-jepa-tour")
    if bot_id == "formation-jepa-roles":
        load_formation_jepa_roles()
        return botbowl.make_bot("formation-jepa-roles")
    if bot_id == "formation-jepa-dref":
        load_formation_jepa_dref()
        return botbowl.make_bot("formation-jepa-dref")
    if bot_id == "formation-hybrid-jepa":
        load_formation_hybrid_jepa()
        return botbowl.make_bot("formation-hybrid-jepa")
    if bot_id == "formation-hybrid-template-jepa":
        load_formation_hybrid_template_jepa()
        return botbowl.make_bot("formation-hybrid-template-jepa")
    if bot_id == "formation-conservative":
        load_formation_conservative()
        return botbowl.make_bot("formation-conservative")
    if bot_id == "prob-ev":
        load_prob_ev()
        return botbowl.make_bot("prob-ev")
    if bot_id == "jepa-decide":
        load_jepa_decide()
        return botbowl.make_bot("jepa-decide")
    if bot_id == "two-ply":
        load_two_ply()
        return botbowl.make_bot("two-ply")

    register_all()
    if bot_id not in botbowl.list_bots():
        raise ValueError(f"Bot '{bot_id}' niedostepny: {st}")
    return botbowl.make_bot(bot_id)

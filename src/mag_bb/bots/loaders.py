"""Lazy loaders for bots in external/."""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

import botbowl

ROOT = Path(__file__).resolve().parents[3]
EXTERNAL = ROOT / "external"
MIMICBOT_DIR = EXTERNAL / "mimicbot-src" / "mimicbot"
DREF_DIR = EXTERNAL / "drefsante"


def _load_module(name: str, path: Path, *, extra_globals: dict | None = None):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Nie mozna zaladowac {path}")
    mod = importlib.util.module_from_spec(spec)
    if extra_globals:
        mod.__dict__.update(extra_globals)
    spec.loader.exec_module(mod)
    return mod


def _ensure_mimicbot_path() -> None:
    mimic_pkg = str(MIMICBOT_DIR)
    if mimic_pkg not in sys.path:
        sys.path.insert(0, mimic_pkg)


def _patch_torch_load() -> None:
    import torch

    if getattr(torch.load, "_mag_bb_patched", False):
        return

    _orig = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig(*args, **kwargs)

    _load._mag_bb_patched = True  # type: ignore[attr-defined]
    torch.load = _load  # type: ignore[assignment]


def load_formation_baseline() -> None:
    from mag_bb.agents.formation_baseline import FormationBaselineBot  # noqa: WPS433

    FormationBaselineBot.register_bot()


def load_formation_gen() -> None:
    from mag_bb.agents.formation_gen import FormationGenBot  # noqa: WPS433

    FormationGenBot.register_bot(max_formation_moves=1, exec_path_prob=0.9, score_margin=0.5)


def load_formation_gen_jepa(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_gen_jepa import FormationGenJepaBot  # noqa: WPS433
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")
    FormationGenJepaBot.register_bot(
        ckpt,
        pick_mode="jepa",
        delta_override=0.0,
        max_formation_moves=1,
        exec_path_prob=0.9,
        score_margin=0.5,
    )


def load_formation_jepa(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_jepa import FormationJepaBot  # noqa: WPS433
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")
    FormationJepaBot.register_bot(ckpt)


def load_formation_jepa_tour(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_jepa_tour import (  # noqa: WPS433
        FormationJepaTourBot,
        tour_gate_defaults,
    )
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")

    pin = tour_gate_defaults()
    FormationJepaTourBot.register_bot(
        ckpt,
        gate_delta=float(pin["gate_delta"]),
        min_path_prob=float(pin["min_path_prob"]),
        offense_only=bool(pin["offense_only"]),
        require_own_bc=bool(pin["require_own_bc"]),
        use_nudges=bool(pin["use_nudges"]),
        noop_gate=bool(pin.get("noop_gate", True)),
    )


def load_formation_jepa_roles(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_jepa_roles import FormationJepaRolesBot  # noqa: WPS433
    from mag_bb.agents.formation_jepa_tour import tour_gate_defaults
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    if "formation-jepa-roles" in [b.lower() for b in botbowl.list_bots()]:
        return
    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")
    pin = tour_gate_defaults()
    FormationJepaRolesBot.register_bot(
        ckpt,
        gate_delta=float(pin["gate_delta"]),
        min_path_prob=float(pin["min_path_prob"]),
        offense_only=bool(pin["offense_only"]),
        require_own_bc=bool(pin["require_own_bc"]),
        use_nudges=bool(pin["use_nudges"]),
        noop_gate=bool(pin.get("noop_gate", True)),
    )


def load_formation_jepa_dref(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_jepa_dref import FormationJepaDrefBot  # noqa: WPS433
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="best")
    FormationJepaDrefBot.register_bot(ckpt)


def load_formation_hybrid_jepa(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_hybrid_jepa import FormationHybridJepaBot  # noqa: WPS433
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")
    pin_path = ROOT / "runs" / "eval" / "hybrid_config.json"
    gate_delta = 0.020
    min_path_prob = 0.50
    exec_path_prob: float | None = None
    offense_only = True
    top_k = 8
    noop_gate = True
    templates_only = False
    generated_only = False
    with_template_nudges = False
    nudge_step = 1
    nudge_max_movers = 2
    exec_fallback = False
    pick_mode = "tie_break"
    blend_weight = 0.75
    max_formation_moves = 1
    gate_delta_template: float | None = None
    gate_delta_generated: float | None = None
    template_bias = 0.0
    min_templates_in_top_k = 0
    min_path_prob_template: float | None = None
    guard_weak_generated = False
    if pin_path.is_file():
        import json

        pin = json.loads(pin_path.read_text(encoding="utf-8"))
        gate_delta = float(pin.get("gate_delta", gate_delta))
        min_path_prob = float(pin.get("min_path_prob", min_path_prob))
        if "exec_path_prob" in pin:
            exec_path_prob = float(pin["exec_path_prob"])
        offense_only = bool(pin.get("offense_only", offense_only))
        top_k = int(pin.get("top_k", top_k))
        noop_gate = bool(pin.get("noop_gate", noop_gate))
        templates_only = bool(pin.get("templates_only", templates_only))
        generated_only = bool(pin.get("generated_only", generated_only))
        with_template_nudges = bool(pin.get("with_template_nudges", with_template_nudges))
        nudge_step = int(pin.get("nudge_step", nudge_step))
        nudge_max_movers = int(pin.get("nudge_max_movers", nudge_max_movers))
        exec_fallback = bool(pin.get("exec_fallback", exec_fallback))
        pick_mode = str(pin.get("pick_mode", pick_mode))
        blend_weight = float(pin.get("blend_weight", blend_weight))
        max_formation_moves = int(pin.get("max_formation_moves", max_formation_moves))
        if "gate_delta_template" in pin and pin["gate_delta_template"] is not None:
            gate_delta_template = float(pin["gate_delta_template"])
        if "gate_delta_generated" in pin and pin["gate_delta_generated"] is not None:
            gate_delta_generated = float(pin["gate_delta_generated"])
        template_bias = float(pin.get("template_bias", template_bias))
        min_templates_in_top_k = int(pin.get("min_templates_in_top_k", min_templates_in_top_k))
        if pin.get("min_path_prob_template") is not None:
            min_path_prob_template = float(pin["min_path_prob_template"])
        guard_weak_generated = bool(pin.get("guard_weak_generated", guard_weak_generated))
    FormationHybridJepaBot.TEMPLATES_ONLY = templates_only
    FormationHybridJepaBot.GENERATED_ONLY = generated_only
    FormationHybridJepaBot.register_bot(
        ckpt,
        gate_delta=gate_delta,
        min_path_prob=min_path_prob,
        exec_path_prob=exec_path_prob,
        noop_gate=noop_gate,
        offense_only=offense_only,
        top_k=top_k,
        templates_only=templates_only,
        generated_only=generated_only,
        with_template_nudges=with_template_nudges,
        nudge_step=nudge_step,
        nudge_max_movers=nudge_max_movers,
        exec_fallback=exec_fallback,
        pick_mode=pick_mode,
        blend_weight=blend_weight,
        max_formation_moves=max_formation_moves,
        gate_delta_template=gate_delta_template,
        gate_delta_generated=gate_delta_generated,
        template_bias=template_bias,
        min_templates_in_top_k=min_templates_in_top_k,
        min_path_prob_template=min_path_prob_template,
        guard_weak_generated=guard_weak_generated,
    )


def load_formation_conservative() -> None:
    from mag_bb.agents.formation_conservative import FormationConservativeBot  # noqa: WPS433

    FormationConservativeBot.register_bot()


def load_formation_hybrid_template_jepa(checkpoint: Path | None = None) -> None:
    _patch_torch_load()
    from mag_bb.agents.formation_hybrid_jepa import FormationHybridTemplateJepaBot  # noqa: WPS433
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    ckpt = checkpoint or resolve_jepa_checkpoint(pin="scripted")
    pin_path = ROOT / "runs" / "eval" / "hybrid_config.json"
    gate_delta = 0.020
    min_path_prob = 0.50
    offense_only = True
    top_k = 8
    if pin_path.is_file():
        import json

        pin = json.loads(pin_path.read_text(encoding="utf-8"))
        gate_delta = float(pin.get("gate_delta", gate_delta))
        min_path_prob = float(pin.get("min_path_prob", min_path_prob))
        offense_only = bool(pin.get("offense_only", offense_only))
        top_k = int(pin.get("top_k", top_k))
    FormationHybridTemplateJepaBot.register_bot(
        ckpt,
        gate_delta=gate_delta,
        min_path_prob=min_path_prob,
        offense_only=offense_only,
        top_k=top_k,
    )


def load_two_ply() -> None:
    if "two-ply" in botbowl.list_bots():
        return
    _ensure_mimicbot_path()
    from mag_bb.agents.two_ply import TwoPlyBot  # noqa: WPS433

    TwoPlyBot.register_bot()


def load_jepa_decide() -> None:
    if "jepa-decide" in botbowl.list_bots():
        return
    _ensure_mimicbot_path()
    from mag_bb.agents.jepa_decide import JepaDecideBot  # noqa: WPS433

    JepaDecideBot.register_bot()


def load_prob_ev() -> None:
    if "prob-ev" in botbowl.list_bots():
        return
    _ensure_mimicbot_path()
    from mag_bb.agents.prob_ev import ProbEvBot  # noqa: WPS433

    ProbEvBot.register_bot()


def load_scripted() -> None:
    if "scripted" in botbowl.list_bots():
        return
    _ensure_mimicbot_path()
    from scripted_bot import ScriptedBot  # noqa: WPS433

    ScriptedBot.register_bot()
    if "scripted" not in botbowl.list_bots():
        botbowl.register_bot("scripted", ScriptedBot)


def load_mimicbot(model_path: Path | None = None) -> None:
    _ensure_mimicbot_path()
    _patch_torch_load()
    from mimicbot import MimicBotAgent  # noqa: WPS433

    if model_path is None:
        model_path = MIMICBOT_DIR / "models" / "mimicbot.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Brak wag: {model_path}")
    MimicBotAgent.register_bot(str(model_path))


def _write_drefsante_cfg() -> None:
    jar = DREF_DIR / "bloodbowl-0.4.jar"
    tmp = DREF_DIR / "tmp"
    cfg = DREF_DIR / "drefsante_bot.cfg"
    tmp.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        f"[setup]\n"
        f"temporaryFolder = {tmp.resolve().as_posix()}/\n"
        f"jarPathName = {jar.resolve().as_posix()}\n",
        encoding="utf-8",
    )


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


def _ensure_java_env() -> None:
    java = _find_java()
    if java is None:
        raise RuntimeError("Brak Java (JDK 11+)")
    jdk_home = java.parent.parent
    os.environ.setdefault("JAVA_HOME", str(jdk_home))
    bin_dir = str(java.parent)
    path = os.environ.get("PATH", "")
    if bin_dir not in path:
        os.environ["PATH"] = bin_dir + os.pathsep + path


def load_drefsante() -> None:
    for name in botbowl.list_bots():
        if "drefsante" in name.lower():
            return
    if "drefsante_bot" in sys.modules:
        return

    wrapper = DREF_DIR / "drefsante_bot.py"
    if not wrapper.is_file():
        raise FileNotFoundError(f"Brak {wrapper}")
    _write_drefsante_cfg()
    _ensure_java_env()
    if str(DREF_DIR) not in sys.path:
        sys.path.insert(0, str(DREF_DIR))
    old_cwd = os.getcwd()
    try:
        os.chdir(DREF_DIR)
        _load_module("drefsante_bot", wrapper)
    finally:
        os.chdir(old_cwd)

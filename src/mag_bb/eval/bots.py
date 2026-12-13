"""Zestawy botów do ewaluacji / turniejów."""

# Wszystkie zarejestrowane w projekcie (mimicbot tylko ręcznie / setup)
ALL_BOTS = (
    "random",
    "scripted",
    "formation-baseline",
    "formation-gen",
    "formation-gen-jepa",
    "formation-jepa",
    "formation-jepa-tour",
    "formation-jepa-roles",
    "formation-jepa-dref",
    "mimicbot",
    "drefsante",
)

# Kanon turnieju RR — główna metryka projektu (najlepszy vs wszystkich)
TOURNAMENT_BOTS = (
    "scripted",
    "drefsante",
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-tour",
)

# Domyślny turniej ablation (bez random i mimicbot)
EVAL_BOTS = (
    "formation-baseline",
    "formation-jepa",
    "formation-jepa-dref",
    "scripted",
    "drefsante",
)

# Alias — ten sam zestaw (drefsante wolny, ale w obiegu turnieju)
EVAL_BOTS_QUICK = EVAL_BOTS

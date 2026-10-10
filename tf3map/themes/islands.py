"""South-East Asian tropical islands: a granite main island divided by a
continuous ridge (a way round one end), granite islands and islets on flat
aprons, a tilted limestone plateau island, sand tombolos, sea karst with a
lagoon island, coral cays, fringing reefs; an optional compact volcano
(isl_volcano=1); no rivers. Its pipeline is tf3map/islands.py `generate`."""
from . import Theme


def generate(args, P):
    """Run the islands pipeline (imported here: the registry stays light)."""
    from ..islands import generate as generate_islands
    return generate_islands(args, P, THEME)


def _params():
    from ..island_params import ISLAND_OVERRIDES, ISLAND_PARAMS
    return dict(ISLAND_PARAMS, **ISLAND_OVERRIDES)


THEME = Theme(
    name="islands",
    title="South-East Asian islands",
    summary="A granite main island divided by a continuous ridge (steep windward side with pocket bays, "
            "broad leeward plains, a lowland way round one end), granite islands and islets on flat aprons, "
            "a limestone plateau island, sand tombolos, sea karst with a lagoon island, coral cays, fringing "
            "reefs; optional compact volcano (isl_volcano=1); sea on all edges, no rivers.",
    inspiration=("Koh Samui / Koh Phangan", "Taiwan's Central Range / Kowloon ridge", "Koh Tao / Lamma",
                 "Nusa Penida", "Koh Nang Yuan / Phi Phi Don", "Phang Nga Bay / El Nido / Koh Hong",
                 "Ternate / Banda Api / Camiguin (optional volcano)"),
    climates=("tropical",),
    defaults={"water": 0.57},
    params=_params(),
    generate=generate,
)

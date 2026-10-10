"""The South China ria coast: today's map, after eastern Guangdong / southern
Fujian. Its pipeline is tf3map/pipeline.py `generate_ria_coast`."""
from . import Theme


def generate(args, P):
    """Run the ria coast pipeline (imported here: the registry stays light)."""
    from ..pipeline import generate_ria_coast
    return generate_ria_coast(args, P, THEME)


THEME = Theme(
    name="ria_coast",
    title="South China ria coast",
    summary="Ria bays and granite islands, a delta, paddy valleys between steep gullied hills, one range "
            "with passes, Danxia mesas, tower karst and karst islands; open sea on one edge.",
    inspiration=("Shantou / Han River delta", "Xiamen", "Hong Kong", "Guilin / Li River", "Danxiashan",
                 "Ha Long Bay"),
    climates=("tropical",),
    defaults={"water": 0.22},
    params={},
    generate=generate,
)

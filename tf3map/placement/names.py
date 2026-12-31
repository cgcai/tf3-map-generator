"""Regional town name pools and suggested industry naming."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .economy import INDUSTRIES
from .grid import cdist

# South China (eastern Guangdong / southern Fujian) place names; the largest
# towns take the first MAJOR names, the rest are drawn at random.
MAJOR: list[str] = ["Shantou", "Chaozhou", "Jieyang", "Shanwei", "Puning"]
NAMES: list[str] = [
    "Haifeng", "Lufeng", "Huilai", "Raoping", "Chenghai", "Nan'ao", "Zhangpu", "Yunxiao",
    "Dongshan", "Zhao'an", "Longhai", "Jinjiang", "Shishi", "Hui'an", "Xiapu", "Fuding", "Taishan",
    "Kaiping", "Enping", "Yangjiang", "Dianbai", "Wuchuan", "Lianjiang", "Chao'an", "Jiexi",
    "Chaoyang", "Haimen", "Gurao", "Dahao", "Huanggang", "Jiazi", "Shenquan", "Jinghai", "Liusha",
    "Fengshun", "Pinghe", "Hua'an", "Changtai", "Tong'an", "Nan'an", "Anxi", "Xianyou", "Fuqing",
    "Changle", "Sanrao", "Anbu", "Jinzao", "Queshi", "Mianhu", "Shaxi", "Xiashan", "Guanbu",
]

# South-East Asian island place names (Thai, Malay / Indonesian, Filipino,
# Taiwanese coast) for the islands theme.
MAJOR_ISL: list[str] = ["Kuah", "Nathon", "Magong", "Hengchun", "Labuan Bajo"]
NAMES_ISL: list[str] = [
    "Patong", "Chalong", "Rawai", "Kata", "Karon", "Kamala", "Lamai", "Chaweng", "Maenam", "Bophut",
    "Thong Sala", "Haad Rin", "Ao Nang", "Saladan", "Ban Tai", "Sanur", "Amed", "Candidasa", "Lovina",
    "Senggigi", "Padang Bai", "Kuta", "Batu Ferringhi", "Teluk Bahang", "Tanjung Bungah", "Tekek",
    "Juara", "Salang", "Air Batang", "Pantai Cenang", "Kenting", "Fangliao", "Checheng", "Donggang",
    "Baisha", "Huxi", "Xiyu", "Coron", "El Nido", "Puerto Galera", "Sabang", "Port Barton", "Moalboal",
    "Panglao", "Alona", "Siquijor", "Malapascua", "Bantayan", "Basco", "Romblon", "Culion", "Taytay",
    "Banda Neira", "Ternate", "Tidore", "Likupang", "Bunaken", "Hin Kong",
]

NAME_SETS: dict[str, tuple[list[str], list[str], str]] = {
    "ria_coast": (MAJOR, NAMES, "Xincun"),
    "islands": (MAJOR_ISL, NAMES_ISL, "Kampung Baru"),
}


def name_industries(T: Any, towns: Sequence[dict[str, Any]], industries: Sequence[dict[str, Any]]) -> None:
    """Assign suggested names ``"<town> <display name>"`` after the nearest town by road."""
    if not towns:
        return
    used: set[str] = set()
    for it in industries:
        src = it.get("town_src", -1)
        ref = divmod(int(src), T.nc) if src is not None and src >= 0 else it["ij"]
        order = sorted(towns, key=lambda t: (t["ij"] != ref, cdist(t["ij"], ref), cdist(t["ij"], it["ij"])))
        kind = INDUSTRIES[it["tag"]]["name"]
        name = next(
            (f"{t['name']} {kind}" for t in order if f"{t['name']} {kind}" not in used),
            f"{order[0]['name']} {kind}",
        )
        used.add(name)
        it["name"] = name

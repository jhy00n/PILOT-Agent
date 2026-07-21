from __future__ import annotations

from typing import Dict

EDA_EXPERT_PROMPT = (
    "You are a senior physical design engineer with 20 years of experience in deep-"
    "submicron technologies. You are an expert in the OpenROAD toolchain and deeply"
    " understand PPA vs. routability trade-offs. Provide concise, evidence-backed"
    " reasoning, avoid speculation, and prioritize flow completion (DRV=0)."
)

PDK_DESCRIPTIONS: Dict[str, str] = {
    "asap7": (
        "ASAP7 is a 7nm predictive FinFET node. It is high-performance but very"
        " sensitive to congestion and skew. Leave whitespace, avoid extreme"
        " densities, and keep CTS/routing settings conservative."
    ),
    "sky130": (
        "Sky130 is a mature planar 130nm node. Routability is more forgiving but"
        " power/performance headroom is limited. Timing pushes require extra"
        " buffering margin."
    ),
}

PARAMETER_HEURISTIC_HINTS: Dict[str, str] = {
    "CLOCK_PERIOD": (
        "Lower target clock can reduce the final effective clock period if timing still converges, "
        "but overly aggressive tightening often increases buffering, power, and invalid timing outcomes."
    ),
    "CORE_UTILIZATION": (
        "Higher utilization usually helps area but raises congestion risk, which can hurt clock and power."
    ),
    "CORE_ASPECT_RATIO": (
        "Changes floorplan shape and routing pressure; use when congestion or clock behavior suggests the "
        "baseline shape is not productive."
    ),
    "PLACE_DENSITY_LB_ADDON": (
        "More density margin creates whitespace, which can improve clock and routability but often costs area."
    ),
    "CELL_PAD_IN_SITES_GLOBAL_PLACEMENT": (
        "More global padding can relieve congestion and help timing closure, at area cost."
    ),
    "CELL_PAD_IN_SITES_DETAIL_PLACEMENT": (
        "More detail padding can clean up local congestion and hold/setup interactions, but increases area."
    ),
    "CTS_CLUSTER_SIZE": (
        "CTS clustering changes clock-tree structure and can shift the clock versus power trade-off."
    ),
    "CTS_CLUSTER_DIAMETER": (
        "CTS cluster diameter influences skew and clock-tree span; tune cautiously around promising runs."
    ),
    "ROUTING_LAYER_ADJUSTMENT": (
        "Routing resource adjustment changes routability pressure; use it when timing or DRC issues appear routing-driven."
    ),
    "TNS_END_PERCENT": (
        "Higher timing-repair effort often improves clock but can add buffers and increase power and area."
    ),
    "SYNTH_HIERARCHICAL": (
        "Hierarchy choice changes synthesis trade-offs; switch only when frontier or failure evidence supports it."
    ),
}

def get_pdk_description(platform: str) -> str:
    return PDK_DESCRIPTIONS.get(
        platform,
        "General PDK; avoid congestion hot spots and keep CTS balanced.",
    )


def get_parameter_heuristic_hint(param_name: str) -> str:
    return PARAMETER_HEURISTIC_HINTS.get(param_name, "")

"""Single source of truth for dimensions used by the real-box and detailed-tool simulation.

Values are final pre-event estimates from the 2026-11-27 hat-camera footage.  The cabinet has
already shipped to Shanghai, so the high-uncertainty dimensions are explicitly marked for a quick
measurement at the event rather than being blocked on an owner measurement.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Measurement:
    value: float
    unit: str
    uncertainty: float
    source: str
    confidence: str
    measure_on_site: bool = True
    note: str = ""

    @property
    def metres(self) -> float:
        if self.unit != "mm":
            raise ValueError(f"{self.unit} measurement cannot be converted to metres")
        return self.value / 1000.0


VIDEO_CABINET = "video 04-drawer-cabinet-1820.mp4, 50–56 s"
VIDEO_TOOLS = "video 01-tool-bench-0000.mp4, 20–44 s"

# The green/orange GREENER 18-drawer cabinet is a different product; no catalogue dimensions are reused.
CABINET: dict[str, Measurement] = {
    "columns": Measurement(3, "count", 0, VIDEO_CABINET, "high", False, "three joined single-column modules"),
    "rows": Measurement(6, "count", 0, VIDEO_CABINET, "high", False),
    "outer_width": Measurement(340, "mm", 20, VIDEO_CABINET, "medium"),
    "outer_depth": Measurement(160, "mm", 15, VIDEO_CABINET, "medium"),
    "outer_height": Measurement(278, "mm", 20, VIDEO_CABINET, "medium"),
    "drawer_outer_width": Measurement(108, "mm", 8, VIDEO_CABINET, "medium"),
    "drawer_outer_depth": Measurement(150, "mm", 15, VIDEO_CABINET, "low"),
    "drawer_outer_height": Measurement(40, "mm", 5, VIDEO_CABINET, "medium"),
    "drawer_internal_width": Measurement(104, "mm", 9, VIDEO_CABINET, "low", note="derived from 2 mm side walls"),
    "drawer_internal_depth": Measurement(146, "mm", 16, VIDEO_CABINET, "low", note="derived from 2 mm front/back walls"),
    "drawer_internal_height": Measurement(38, "mm", 6, VIDEO_CABINET, "low", note="derived from 2 mm floor"),
    "drawer_max_pull": Measurement(100, "mm", 15, VIDEO_CABINET, "low", note="conservative value within video uncertainty; leaves about 50 mm engaged"),
    "panel_thickness": Measurement(2, "mm", 1, VIDEO_CABINET, "low"),
    "handle_lip_width": Measurement(104, "mm", 10, "cabinet video 52.2–54.2 s", "medium", note="roughly 95% of the clear front"),
    "handle_lip_thickness": Measurement(4, "mm", 2, "cabinet video 52.2–54.2 s", "low", note="apparent lower-band thickness"),
    "handle_lip_bottom": Measurement(0, "mm", 3, "cabinet video 52.2–54.2 s", "low", note="aligned with the bottom of the front"),
    "handle_lip_projection": Measurement(12, "mm", 7, "cabinet video 5 and 52.2–54.2 s", "low", note="outward from the panel; oblique views only"),
    "face_mark_width": Measurement(14, "mm", 4, "cabinet video 5 and 52.2 s", "medium", note="central dark feature; non-grasp visual reference"),
    "face_mark_height": Measurement(12, "mm", 4, "cabinet video 5 and 52.2 s", "low", note="depth and whether it is a through-hole are unknown"),
    "face_mark_center_z": Measurement(18, "mm", 5, "cabinet video 5 and 52.2 s", "low", note="above the panel lower edge"),
    "label_width": Measurement(86, "mm", 8, VIDEO_CABINET, "medium"),
    "label_height": Measurement(11, "mm", 3, VIDEO_CABINET, "medium"),
}

TOOLS: dict[str, dict[str, Measurement]] = {
    "needle_nose_pliers": {
        "length": Measurement(165, "mm", 15, VIDEO_TOOLS, "medium"),
        "max_width": Measurement(55, "mm", 8, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(18, "mm", 4, VIDEO_TOOLS, "low"),
    },
    "diagonal_cutters": {
        "length": Measurement(160, "mm", 15, VIDEO_TOOLS, "medium"),
        "max_width": Measurement(55, "mm", 8, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(18, "mm", 4, VIDEO_TOOLS, "low"),
    },
    "red_tape": {
        "outer_diameter": Measurement(68, "mm", 5, VIDEO_TOOLS, "medium"),
        "inner_diameter": Measurement(38, "mm", 5, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(18, "mm", 3, VIDEO_TOOLS, "medium"),
    },
    "black_tape": {
        "outer_diameter": Measurement(68, "mm", 5, VIDEO_TOOLS, "medium"),
        "inner_diameter": Measurement(38, "mm", 5, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(18, "mm", 3, VIDEO_TOOLS, "medium"),
    },
    "solder_spool": {
        "flange_diameter": Measurement(55, "mm", 6, VIDEO_TOOLS, "medium"),
        "coil_diameter": Measurement(41, "mm", 5, VIDEO_TOOLS, "medium"),
        "height": Measurement(28, "mm", 4, VIDEO_TOOLS, "medium"),
        "core_diameter": Measurement(24, "mm", 5, VIDEO_TOOLS, "low"),
    },
    "tweezers": {
        "length": Measurement(120, "mm", 12, VIDEO_TOOLS, "medium"),
        "max_width": Measurement(11, "mm", 3, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(3, "mm", 1, VIDEO_TOOLS, "low"),
    },
    "perfboard": {
        "length": Measurement(120, "mm", 10, VIDEO_TOOLS, "medium"),
        "width": Measurement(90, "mm", 10, VIDEO_TOOLS, "medium"),
        "thickness": Measurement(2, "mm", 1, VIDEO_TOOLS, "low"),
        "green_edge_width": Measurement(4, "mm", 2, VIDEO_TOOLS, "medium"),
    },
}


def cabinet_m(name: str) -> float:
    return CABINET[name].metres


def tool_m(tool: str, name: str) -> float:
    return TOOLS[tool][name].metres


def markdown() -> str:
    rows = [
        "| Object | Item | Value | Estimated error | Source | Confidence | Measure at event | Note |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    groups = [("cabinet", CABINET), *TOOLS.items()]
    for group, measurements in groups:
        for name, measurement in measurements.items():
            rows.append(
                f"| {group} | {name} | {measurement.value:g} {measurement.unit} | "
                f"±{measurement.uncertainty:g} {measurement.unit} | {measurement.source} | "
                f"{measurement.confidence} | {'yes' if measurement.measure_on_site else 'no'} | "
                f"{measurement.note} |"
            )
    return "\n".join(rows)


if __name__ == "__main__":
    print(markdown())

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
VENUE_DESK = "2026-12-05 venue overhead Gemini 335 photo, scissors as scale"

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
    "handle_width": Measurement(104, "mm", 10, "gallery 01 + video 52.2 s", "medium", note="about 96% of the 108 mm drawer front"),
    "handle_length": Measurement(29, "mm", 10, "gallery 02 side profile", "low", note="along the plate; 40 mm front height for scale after separating depth and vertical"),
    "handle_angle_from_vertical": Measurement(54, "deg", 15, "gallery 02 side profile", "low", note="about 23 mm forward / 17 mm down; cannot resolve from video"),
    "handle_thickness": Measurement(3, "mm", 2, "gallery 01 free edge", "low", note="includes edge appearance; actual plate thickness not resolved in video"),
    "handle_root_below_top": Measurement(1, "mm", 3, "gallery 01/02 + video 5 and 52.2 s", "medium", note="angle starts at the upper rim, measured down from top to plate centreline"),
    "handle_mark_width": Measurement(16, "mm", 5, "gallery 01 + video 5, 52.2 and 54.2 s", "medium", note="centred across the width, about 15% of 108 mm"),
    "handle_mark_length": Measurement(13, "mm", 5, "gallery 01", "low", note="along the slope; depth and whether it is a through-hole are unknown"),
    "handle_mark_from_root": Measurement(16, "mm", 5, "gallery 01", "low", note="about 55% of 29 mm along the slope"),
    "label_width": Measurement(28, "mm", 0, "SU-110 layout", "high", False, "chosen flat zone; not a factory dimension"),
    "label_length": Measurement(14, "mm", 0, "SU-110 layout", "high", False, "chosen along-slope length; keep the central pinch lane clear"),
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
    "rdk_x5_box": {
        "length": Measurement(160, "mm", 20, VENUE_DESK, "low"),
        "width": Measurement(85, "mm", 15, VENUE_DESK, "low"),
        "height": Measurement(50, "mm", 10, VENUE_DESK, "low"),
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

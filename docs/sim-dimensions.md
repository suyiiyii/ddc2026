# Competition cabinet and detailed-tool dimensions

`src/ddc/sim/dimensions.py` is the single editable source for every value below. This table is a generated review view; regenerate it with:

```bash
uv run python -m ddc.sim.dimensions
```

The cabinet had already shipped to Shanghai before this pass, so there is no owner measurement. Estimates use the least distorted centre area of the 720p wide-angle footage, repeated views, an adult hand (about 85 ± 10 mm palm width), and the neighboring 68 ± 5 mm electrician-tape rolls as scale references. Edge-of-frame views were excluded because the hat camera has visible barrel distortion. The estimated error column includes reference-size and perspective uncertainty.

No logo or model number is readable in the footage. The green/orange GREENER 18-drawer cabinet is a different product; no catalogue dimensions are reused.

The current handle model follows SU-106 gallery 01/02: a near-full-width clear plate slopes down from the upper edge. The apparent lower horizontal strip is its free edge, not a second pull lip. Video frames at 5.0, 52.2 and 54.2 s support the upper root and small centre mark; they do not resolve section thickness, slope or whether the mark is a hole. The collision model uses a single solid plate and leaves the panel intact.

Normalize width against the estimated 108 ±8 mm front: at 52.2 s the plate occupies about 258 px of the roughly 270 px front. In 02 the close-side root-to-tip vector (~−88, 113 px) is split along the case depth and vertical axes; the vertical component is roughly 70 px against about 185 px of panel height. Using 40 ±5 mm for that height with approximate perspective correction gives about 23 mm forward and 17 mm down (±10 mm and ±8 mm respectively). These are rough dimensions, not a calibrated reconstruction or catalogue measurements. The shallow corner detail and reinforcement ribs are not modelled.

| Object | Item | Value | Estimated error | Source | Confidence | Measure at event | Note |
|---|---|---:|---:|---|---|---|---|
| cabinet | columns | 3 count | ±0 count | video `04-drawer-cabinet-1820.mp4`, 50–56 s | high | no | three joined single-column modules |
| cabinet | rows | 6 count | ±0 count | video `04-drawer-cabinet-1820.mp4`, 50–56 s | high | no | |
| cabinet | outer_width | 340 mm | ±20 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | medium | yes | |
| cabinet | outer_depth | 160 mm | ±15 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | medium | yes | |
| cabinet | outer_height | 278 mm | ±20 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | medium | yes | |
| cabinet | drawer_outer_width | 108 mm | ±8 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | medium | yes | |
| cabinet | drawer_outer_depth | 150 mm | ±15 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | low | yes | |
| cabinet | drawer_outer_height | 40 mm | ±5 mm | video `04-drawer-cabinet-1820.mp4`, 50–56 s | medium | yes | |
| cabinet | drawer_internal_width | 104 mm | ±9 mm | video estimate | low | yes | derived from 2 mm side walls |
| cabinet | drawer_internal_depth | 146 mm | ±16 mm | video estimate | low | yes | derived from 2 mm front/back walls |
| cabinet | drawer_internal_height | 38 mm | ±6 mm | video estimate | low | yes | derived from 2 mm floor |
| cabinet | drawer_max_pull | 100 mm | ±15 mm | video estimate | low | yes | conservative planning travel |
| cabinet | panel_thickness | 2 mm | ±1 mm | video estimate | low | yes | |
| cabinet | handle_width | 104 mm | ±10 mm | gallery 01 + video 52.2 s | medium | yes | about 96% of the 108 mm drawer front |
| cabinet | handle_length | 29 mm | ±10 mm | gallery 02 side profile | low | yes | along the plate; 40 mm front height for scale after separating depth and vertical |
| cabinet | handle_angle_from_vertical | 54 deg | ±15 deg | gallery 02 side profile | low | yes | about 23 mm forward / 17 mm down; cannot resolve from video |
| cabinet | handle_thickness | 3 mm | ±2 mm | gallery 01 free edge | low | yes | includes edge appearance; actual plate thickness not resolved in video |
| cabinet | handle_root_below_top | 1 mm | ±3 mm | gallery 01/02 + video 5 and 52.2 s | medium | yes | angle starts at the upper rim, measured down from top to plate centreline |
| cabinet | handle_mark_width | 16 mm | ±5 mm | gallery 01 + video 5, 52.2 and 54.2 s | medium | yes | centred across the width, about 15% of 108 mm |
| cabinet | handle_mark_length | 13 mm | ±5 mm | gallery 01 | low | yes | along the slope; depth and whether it is a through-hole are unknown |
| cabinet | handle_mark_from_root | 16 mm | ±5 mm | gallery 01 | low | yes | about 55% of 29 mm along the slope |
| cabinet | label_width | 28 mm | ±0 mm | SU-110 layout | high | no | chosen flat zone; not a factory dimension |
| cabinet | label_length | 14 mm | ±0 mm | SU-110 layout | high | no | chosen along-slope length; keep the central pinch lane clear |
| yellow needle-nose pliers | length | 165 mm | ±15 mm | video `01-tool-bench-0000.mp4`, 20–44 s | medium | yes | |
| yellow needle-nose pliers | max width | 55 mm | ±8 mm | same | medium | yes | |
| yellow needle-nose pliers | thickness | 18 mm | ±4 mm | same | low | yes | |
| blue diagonal cutters | length | 160 mm | ±15 mm | same | medium | yes | |
| blue diagonal cutters | max width | 55 mm | ±8 mm | same | medium | yes | |
| blue diagonal cutters | thickness | 18 mm | ±4 mm | same | low | yes | |
| red tape | outer / inner diameter | 68 / 38 mm | ±5 / ±5 mm | same | medium | yes | segmented box ring in MuJoCo |
| red tape | thickness | 18 mm | ±3 mm | same | medium | yes | |
| black tape | outer / inner diameter | 68 / 38 mm | ±5 / ±5 mm | same | medium | yes | segmented box ring in MuJoCo |
| black tape | thickness | 18 mm | ±3 mm | same | medium | yes | |
| solder spool | flange / coil / core diameter | 55 / 41 / 24 mm | ±6 / ±5 / ±5 mm | same | medium / low core | yes | white flanges, silver coil |
| solder spool | height | 28 mm | ±4 mm | same | medium | yes | |
| tweezers | length / max width / thickness | 120 / 11 / 3 mm | ±12 / ±3 / ±1 mm | same | medium / low thickness | yes | |
| green-edge perfboard | length / width / thickness | 120 / 90 / 2 mm | ±10 / ±10 / ±1 mm | same | medium / low thickness | yes | |
| green-edge perfboard | edge width | 4 mm | ±2 mm | same | medium | yes | |
| RDK X5 box | length / width / height | 160 / 85 / 50 mm | ±20 / ±15 / ±10 mm | 2026-12-05 venue overhead Gemini 335 photo, scissors as scale | low | yes | `--scene real` only |

## Event measurements with the highest leverage

Before real-arm teaching, measure cabinet and internal drawer dimensions, maximum safe pull, and the plate section, its projection, and clearance to the table and adjacent drawer. Do not change the 80 mm grasp-width or workspace safety limits to fit the model.

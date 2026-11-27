# Competition cabinet and detailed-tool dimensions

`src/ddc/sim/dimensions.py` is the single editable source for every value below. This table is a generated review view; regenerate it with:

```bash
uv run python -m ddc.sim.dimensions
```

The cabinet had already shipped to Shanghai before this pass, so there is no owner measurement. Estimates use the least distorted centre area of the 720p wide-angle footage, repeated views, an adult hand (about 85 ± 10 mm palm width), and the neighboring 68 ± 5 mm electrician-tape rolls as scale references. Edge-of-frame views were excluded because the hat camera has visible barrel distortion. The estimated error column includes reference-size and perspective uncertainty.

No logo or model number is readable in the footage. The green/orange GREENER 18-drawer cabinet is a different product; no catalogue dimensions are reused.

The grippable feature is the molded clear lip along the lower edge, not the small dark mark near the centre. In `04-drawer-cabinet-1820.mp4` at 51.7–52.2 s a finger bears under the lip; at 52.2–54.2 s the lip projects past the front plane. At 53–57.3 s it is visible across several fronts, including below a label; not every cell can be identified. The lip is parallel to the front edge, with projection in the pull direction. The existing round-feature model targeted the wrong surface.

Lip estimates use the photographed face as a scale (108 ±8 mm wide, 40 ±5 mm high, themselves video estimates). At 52.2 s the lip spans about 95% of the ~260 px face; its ~7 px vertical band is about one tenth of the ~65 px apparent face height. In the oblique frames at 5 and 52.2–54.2 s, the end profile is roughly 15–25 px across the projecting direction versus a ~250–270 px face; foreshortening makes the depth only an order-of-magnitude estimate. No calibrated side view, lip cross-section, or bore depth is available. The collision face stays solid and the centre mark is visual only.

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
| cabinet | handle_lip_width | 104 mm | ±10 mm | cabinet video 52.2–54.2 s | medium | yes | roughly 95% of the clear front |
| cabinet | handle_lip_thickness | 4 mm | ±2 mm | cabinet video 52.2–54.2 s | low | yes | apparent lower-band thickness |
| cabinet | handle_lip_bottom | 0 mm | ±3 mm | cabinet video 52.2–54.2 s | low | yes | aligned with the bottom of the front |
| cabinet | handle_lip_projection | 12 mm | ±7 mm | cabinet video 5 and 52.2–54.2 s | low | yes | outward from the panel; oblique views only |
| cabinet | face_mark_width | 14 mm | ±4 mm | cabinet video 5 and 52.2 s | medium | yes | non-grasp visual reference |
| cabinet | face_mark_height | 12 mm | ±4 mm | cabinet video 5 and 52.2 s | low | yes | bore shape and depth unknown |
| cabinet | face_mark_center_z | 18 mm | ±5 mm | cabinet video 5 and 52.2 s | low | yes | above the panel lower edge |
| cabinet | label_width | 86 mm | ±8 mm | video close-up at 55 s | medium | yes | |
| cabinet | label_height | 11 mm | ±3 mm | video close-up at 55 s | medium | yes | |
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

## Event measurements with the highest leverage

Before real-arm teaching, measure cabinet and internal drawer dimensions, maximum safe pull, lip width, thickness, outward projection and free clearance below the bottom-row lip. The low lip, closed panel and table all constrain pinch approach. Do not change the 80 mm grasp-width or workspace safety limits to fit the model.

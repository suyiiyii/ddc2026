"""Build, verify, export, and render the complete PiPER-X end-effector 3D model:
flange + agx_gripper + +50mm finger extensions + Gemini305_Gripper_Tilt_45deg + Orbbec Gemini 305.
All coordinates in flange_link (= tcp_link) frame unless noted.
"""
import json
import math
import os
import struct
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT_DIR = Path("/root/agx_arm_ws/grasp_anything/end_effector_model")
MESH_DIR = Path("/root/agx_arm_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf")
EXT_STL = Path("/root/agx_arm_ws/grasp_anything/finger_extension/finger_ext_c015.stl")


def load_binary_stl(path: Path, scale: float = 1000.0) -> np.ndarray:
    """Return (N, 3, 3) float32 triangle vertices in mm."""
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = np.frombuffer(f.read(n * 50), dtype=np.dtype([
            ("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")
        ]))
        tris = raw["v"].reshape(-1, 3, 3).astype(np.float32) * scale
    return tris


def save_binary_stl(path: Path, tris_mm: np.ndarray, scale: float = 0.001):
    """Save (N, 3, 3) triangle vertices (mm -> m by default) to binary STL."""
    tris = (tris_mm * scale).astype(np.float32)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(lens, 1e-12))
    out = np.zeros(len(tris), dtype=np.dtype([
        ("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")
    ]))
    out["n"] = nrm
    out["v"] = tris.reshape(-1, 9)
    with open(path, "wb") as f:
        hdr = b"PiPER-X End-Effector Assembly (meters, flange_link frame)".ljust(80, b"\x00")[:80]
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(out.tobytes())


def extrude_convex_poly_z(poly_xy, z0, z1):
    """Extrude CCW 2D convex polygon along Z from z0 to z1 -> (M, 3, 3) tris."""
    pts = np.asarray(poly_xy, dtype=np.float32)
    n = len(pts)
    cx, cy = pts.mean(axis=0)
    tris = []
    # bottom (z0, normal -Z) & top (z1, normal +Z)
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        tris.append([[cx, cy, z0], [p1[0], p1[1], z0], [p0[0], p0[1], z0]])
        tris.append([[cx, cy, z1], [p0[0], p0[1], z1], [p1[0], p1[1], z1]])
        # side quad
        a0, a1 = [p0[0], p0[1], z0], [p1[0], p1[1], z0]
        b0, b1 = [p0[0], p0[1], z1], [p1[0], p1[1], z1]
        tris.append([a0, a1, b1])
        tris.append([a0, b1, b0])
    return np.asarray(tris, dtype=np.float32)


def extrude_convex_poly_x(poly_yz, x0, x1):
    """Extrude CCW 2D convex polygon in (Y,Z) along X from x0 to x1 -> (M, 3, 3) tris."""
    pts = np.asarray(poly_yz, dtype=np.float32)
    n = len(pts)
    cy, cz = pts.mean(axis=0)
    tris = []
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        tris.append([[x0, cy, cz], [x0, p1[0], p1[1]], [x0, p0[0], p0[1]]])
        tris.append([[x1, cy, cz], [x1, p0[0], p0[1]], [x1, p1[0], p1[1]]])
        a0, a1 = [x0, p0[0], p0[1]], [x0, p1[0], p1[1]]
        b0, b1 = [x1, p0[0], p0[1]], [x1, p1[0], p1[1]]
        tris.append([a0, a1, b1])
        tris.append([a0, b1, b0])
    return np.asarray(tris, dtype=np.float32)


def make_cylinder_z(cx, cy, z0, z1, r, segs=20):
    ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    poly = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])
    return extrude_convex_poly_z(poly, z0, z1)


def make_chamfered_rect(w, h, c):
    hw, hh = w / 2.0, h / 2.0
    return [
        (-hw + c, -hh), (hw - c, -hh),
        (hw, -hh + c), (hw, hh - c),
        (hw - c, hh), (-hw + c, hh),
        (-hw, hh - c), (-hw, -hh + c),
    ]


def build_bracket_local() -> np.ndarray:
    """Exact geometry of Gemini305_Gripper_Tilt_45deg.step in bracket local frame (mm)."""
    # Split 12-gon base plate (Z in [0, 4.0]) into 5 convex horizontal bands
    bands = [
        [(-8.5, -6.0), (8.5, -6.0), (10.0, -4.5), (-10.0, -4.5)],
        [(-10.0, -4.5), (10.0, -4.5), (10.0, 7.0), (-10.0, 7.0)],
        [(-10.0, 7.0), (10.0, 7.0), (17.0, 15.0), (-17.0, 15.0)],
        [(-17.0, 15.0), (17.0, 15.0), (17.0, 54.0), (-17.0, 54.0)],
        [(-17.0, 54.0), (17.0, 54.0), (15.0, 56.0), (-15.0, 56.0)],
    ]
    parts = [extrude_convex_poly_z(b, 0.0, 4.0) for b in bands]
    # 45 deg wedge: X in [-16, 16], YZ quad (38.40, 4.00) -> (53.95, 4.00) -> (53.95, 28.98) -> (38.40, 13.42)
    wedge_yz = [(38.40, 4.00), (53.95, 4.00), (53.95, 28.98), (38.40, 13.42)]
    parts.append(extrude_convex_poly_x(wedge_yz, -16.0, 16.0))
    return np.concatenate(parts, axis=0)


def build_gemini305_local() -> dict:
    """Detailed Orbbec Gemini 305 (42 x 42 x 23 mm) in camera frame (mm):
    origin at rear mounting face center (between 2x M3 @ +-10mm), +Z optical axis, +X right, +Y down.
    """
    body = extrude_convex_poly_z(make_chamfered_rect(42.0, 42.0, 4.0), 0.0, 21.5)
    # Recessed black front optical glass window
    bezel = extrude_convex_poly_z(make_chamfered_rect(37.0, 37.0, 3.0), 21.5, 23.0)
    # Dual IR stereo lenses, center RGB lens, lower IR projector
    lenses = np.concatenate([
        make_cylinder_z(-11.5, -4.0, 22.8, 23.8, 4.2, 18),  # IR left
        make_cylinder_z(+11.5, -4.0, 22.8, 23.8, 4.2, 18),  # IR right
        make_cylinder_z(0.0, -4.0, 22.8, 23.7, 3.6, 18),    # RGB center
        make_cylinder_z(0.0, +8.5, 22.8, 23.6, 3.2, 16),    # IR projector
    ], axis=0)
    # USB-C port detail on side (+X face)
    usbc = extrude_convex_poly_x(make_chamfered_rect(9.0, 3.8, 1.2), 20.5, 22.0)
    usbc[:, :, 2] += 10.5
    return {"body": body, "bezel": bezel, "lenses": lenses, "usbc": usbc}


def transform_tris(tris: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pts = tris.reshape(-1, 3)
    out = pts @ R.T + t
    return out.reshape(-1, 3, 3).astype(np.float32)


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def decimate_tris_spatial(tris: np.ndarray, max_tris: int = 1200) -> np.ndarray:
    """Simple spatial-preserving uniform subsampling + thin-triangle pruning for interactive viewer."""
    if len(tris) <= max_tris:
        return tris
    # Compute triangle areas and keep largest + representative sample
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    # Keep top 50% by area, then uniform stride on the rest
    n_top = int(max_tris * 0.65)
    order = np.argsort(areas)[::-1]
    keep_top = order[:n_top]
    rest = order[n_top:]
    n_rest = max_tris - n_top
    if len(rest) > 0 and n_rest > 0:
        idx = np.linspace(0, len(rest) - 1, n_rest, dtype=int)
        keep = np.concatenate([keep_top, rest[idx]])
    else:
        keep = keep_top
    return tris[keep]


def assemble(open_width_mm: float = 60.0):
    """Assemble all parts in flange_link (= tcp_link) frame (mm)."""
    half = open_width_mm / 2.0

    # 1. Flange (identity)
    flange = load_binary_stl(MESH_DIR / "piper_x/meshes/flange.stl", 1000.0)

    # 2. Gripper base: xyz=[0,0,4.5], rpy=[0,0,+90deg]
    R_gb = rot_z(90.0)
    t_gb = np.array([0.0, 0.0, 4.5], dtype=np.float32)
    gbase_raw = load_binary_stl(MESH_DIR / "agx_gripper/meshes/gripper_base.stl", 1000.0)
    gbase = transform_tris(gbase_raw, R_gb, t_gb)

    # 3. Fingers + +50mm extensions
    f1_raw = load_binary_stl(MESH_DIR / "agx_gripper/meshes/gripper_link1.stl", 1000.0)
    f2_raw = load_binary_stl(MESH_DIR / "agx_gripper/meshes/gripper_link2.stl", 1000.0)
    ext_raw = load_binary_stl(EXT_STL, 1.0)  # already in mm, in finger frame!

    # URDF gripper_joint1: in gripper_base, xyz=[0,0,138], rpy=[+90,0,0], slide +half along child +z
    R_f1_gb = rot_x(90.0)
    t_f1_gb = np.array([0.0, 0.0, 138.0], dtype=np.float32) + R_f1_gb @ np.array([0.0, 0.0, half], dtype=np.float32)
    R_f1 = R_gb @ R_f1_gb
    t_f1 = R_gb @ t_f1_gb + t_gb

    # URDF gripper_joint2: in gripper_base, xyz=[0,0,138], rpy=[+90,0,-180], slide +half along child +z
    R_f2_gb = rot_z(-180.0) @ rot_x(90.0)
    t_f2_gb = np.array([0.0, 0.0, 138.0], dtype=np.float32) + R_f2_gb @ np.array([0.0, 0.0, half], dtype=np.float32)
    R_f2 = R_gb @ R_f2_gb
    t_f2 = R_gb @ t_f2_gb + t_gb

    f1 = transform_tris(f1_raw, R_f1, t_f1)
    f2 = transform_tris(f2_raw, R_f2, t_f2)
    ext1 = transform_tris(ext_raw, R_f1, t_f1)
    ext2 = transform_tris(ext_raw, R_f2, t_f2)

    # 4. Wrist Camera Bracket (Gemini305_Gripper_Tilt_45deg.step)
    # Mounted on gripper_base top ear 2x M3 holes: x_gb=-38.58, y_gb=+0.21, z_gb=52.50 (+Z face)
    # Bracket +X -> +Y_gb (-X_f), +Y -> -X_gb (-Y_f), +Z -> +Z_gb (+Z_f)
    R_brk_gb = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    t_brk_gb = np.array([-38.58, 0.21, 52.50], dtype=np.float32)
    R_brk = R_gb @ R_brk_gb  # diag(-1, -1, +1) = rot_z(180)
    t_brk = R_gb @ t_brk_gb + t_gb  # [-0.21, -38.58, 57.00]
    brk_local = build_bracket_local()
    bracket = transform_tris(brk_local, R_brk, t_brk)

    # 5. Orbbec Gemini 305 (42 x 42 x 23 mm) mounted on bracket's 45-deg face at (0, 46.17, 21.20)
    # Camera local: +X right = +X_f, +Y down = [0, +cos45, -sin45], +Z optical = [0, +sin45, +cos45] -> R_x(-45deg)!
    R_cam = rot_x(-45.0)
    t_cam_mount = R_brk @ np.array([0.0, 46.17, 21.20], dtype=np.float32) + t_brk  # [-0.21, -84.75, 78.20]
    cam_parts_local = build_gemini305_local()
    cam_body = transform_tris(cam_parts_local["body"], R_cam, t_cam_mount)
    cam_bezel = transform_tris(cam_parts_local["bezel"], R_cam, t_cam_mount)
    cam_lenses = transform_tris(cam_parts_local["lenses"], R_cam, t_cam_mount)
    cam_usbc = transform_tris(cam_parts_local["usbc"], R_cam, t_cam_mount)

    return {
        "flange": flange,
        "gripper_base": gbase,
        "finger1": f1,
        "finger2": f2,
        "ext1": ext1,
        "ext2": ext2,
        "bracket": bracket,
        "cam_body": cam_body,
        "cam_bezel": cam_bezel,
        "cam_lenses": cam_lenses,
        "cam_usbc": cam_usbc,
        "meta": {
            "open_width_mm": open_width_mm,
            "t_brk": t_brk.tolist(),
            "t_cam_mount": t_cam_mount.tolist(),
            "cam_center": (t_cam_mount + R_cam @ np.array([0, 0, 11.5], dtype=np.float32)).tolist(),
            "cam_lens_center": (t_cam_mount + R_cam @ np.array([0, 0, 23.0], dtype=np.float32)).tolist(),
            "cam_optical_axis": (R_cam @ np.array([0, 0, 1], dtype=np.float32)).tolist(),
            "R_cam": R_cam.tolist(),
            "brk_local": brk_local,
            "cam_local": np.concatenate(list(cam_parts_local.values()), axis=0),
        }
    }


def make_box_edges(dims_mm, center_mm, R=None):
    """Return 12 line segments (12, 2, 3) for wireframe oriented bounding box."""
    dx, dy, dz = [d / 2.0 for d in dims_mm]
    corners = np.array([
        [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
        [-dx, -dy,  dz], [dx, -dy,  dz], [dx, dy,  dz], [-dx, dy,  dz],
    ], dtype=np.float32)
    if R is not None:
        corners = corners @ R.T
    corners = corners + np.asarray(center_mm, dtype=np.float32)
    idx = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    return np.array([[corners[i], corners[j]] for i, j in idx], dtype=np.float32)


def get_collision_boxes():
    """Exact MoveIt agx_gripper_proxy collision boxes (mm) matching cloud_scene.py."""
    R_cam = rot_x(-45.0)
    return [
        ("gripper_base+fingers", [95.0, 55.0, 132.0], [0.0, 0.0, 68.0], None),
        ("finger_ext (+50mm)", [88.0, 28.0, 59.0], [0.0, 0.0, 163.0], None),
        ("bracket_45deg", [36.0, 64.0, 31.0], [-0.2, -63.6, 72.5], None),
        ("gemini305_cam (45°)", [46.0, 46.0, 27.0], [-0.2, -76.6, 86.3], R_cam),
    ]


def render_4views(parts: dict, out_png: Path):
    fig = plt.figure(figsize=(16, 12), facecolor="#111827")
    fig.suptitle(
        "PiPER-X End-Effector 3D Assembly: Gripper + 50mm Extension + 45° Bracket + Orbbec Gemini 305",
        color="#f9fafb", fontsize=15, fontweight="bold", y=0.97
    )

    # Color palette matching real hardware photo!
    styles = [
        ("flange",       "#64748b", 0.95, 600),
        ("gripper_base", "#334155", 0.92, 1600),
        ("finger1",      "#1e293b", 0.95, 700),
        ("finger2",      "#1e293b", 0.95, 700),
        ("ext1",         "#881337", 0.98, 900),   # maroon printed extension
        ("ext2",         "#881337", 0.98, 900),
        ("bracket",      "#2563eb", 0.98, 500),   # blue printed 45° bracket
        ("cam_body",     "#cbd5e1", 0.98, 400),   # silver Gemini 305 body
        ("cam_bezel",    "#0f172a", 1.00, 200),   # black glass front
        ("cam_lenses",   "#38bdf8", 1.00, 300),   # cyan optical lenses
        ("cam_usbc",     "#475569", 1.00, 100),
    ]

    dec = {name: decimate_tris_spatial(parts[name], lim) for name, _, _, lim in styles}
    boxes = get_collision_boxes()
    meta = parts["meta"]
    lens = np.array(meta["cam_lens_center"])
    axis = np.array(meta["cam_optical_axis"])

    views = [
        ("Isometric 3D View", 22, -48, False),
        ("Side View YZ (45 deg Cam Aim & +50mm Ext)", 0, 0, True),
        ("Front View XZ (Jaw Opening Plane)", 0, -90, False),
        ("Rear-Iso + MoveIt Collision Proxy", 18, -135, True),
    ]

    for idx, (title, elev, azim, show_boxes) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#1e293b")
        for name, color, alpha, _ in styles:
            tris = dec[name]
            poly = Poly3DCollection(tris, facecolors=color, linewidths=0, alpha=alpha, shade=True)
            ax.add_collection3d(poly)

        # Draw optical axis & 60° FOV rays from Gemini 305 lens
        p_hit = lens + axis * 135.0
        ax.plot([lens[0], p_hit[0]], [lens[1], p_hit[1]], [lens[2], p_hit[2]],
                color="#22d3ee", lw=2.0, ls="--", label="Optical Axis (45°)")
        # Mark fingertip plane z=192.5 and grasp pad z=172.5
        ax.scatter([0], [0], [192.5], color="#f43f5e", s=45, depthshade=False)
        ax.scatter([0], [0], [172.5], color="#fbbf24", s=45, depthshade=False)
        if idx == 2:
            ax.text(0, 10, 194, "Fingertip z=192.5mm", color="#fda4af", fontsize=8.5)
            ax.text(0, 10, 170, "Grasp Pad z=172.5mm", color="#fde68a", fontsize=8.5)
            ax.text(0, -108, 102, "Gemini 305\n(42×42×23mm)", color="#e2e8f0", fontsize=8.5)
            ax.text(0, -105, 58, "45° Bracket", color="#93c5fd", fontsize=8.5)

        if show_boxes and idx in (2, 4):
            for bname, dims, ctr, R in boxes:
                segs = make_box_edges(dims, ctr, R)
                col = "#f59e0b" if "cam" in bname or "bracket" in bname else "#10b981"
                for seg in segs:
                    ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=col, lw=1.2, alpha=0.85)

        ax.set_title(title, color="#f1f5f9", fontsize=11, pad=6)
        ax.set_xlabel("X (mm, jaw)", color="#94a3b8", fontsize=8)
        ax.set_ylabel("Y (mm, cam=-Y)", color="#94a3b8", fontsize=8)
        ax.set_zlabel("Z (mm, +tip)", color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#94a3b8", labelsize=7)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, color="#334155", alpha=0.35)

        # Equal aspect ratio centered on assembly
        ax.set_xlim(-105, 105)
        ax.set_ylim(-120, 90)
        ax.set_zlim(-5, 205)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(
        0.5, 0.008,
        "Cyan dashed: Gemini 305 45° optical axis (intersects jaw center at z=163.0 mm) | "
        "Green/Orange wireframes: MoveIt AttachedCollisionObject proxy boxes | Open width = 60 mm",
        ha="center", color="#cbd5e1", fontsize=9.5
    )
    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def export_viewer_json(out_json: Path):
    """Export compact decimated triangles (mm) at open=0 so JS viewer can animate jaw opening 0..100mm!"""
    p0 = assemble(open_width_mm=0.0)
    # Budgets chosen so total JSON stays super fast (~180KB) and renders at 60 FPS in browser Canvas/WebGL
    budgets = {
        "flange": 320,
        "gripper_base": 900,
        "finger1": 360,
        "finger2": 360,
        "ext1": 450,
        "ext2": 450,
        "bracket": 300,
        "cam_body": 200,
        "cam_bezel": 120,
        "cam_lenses": 160,
        "cam_usbc": 60,
    }
    data = {"parts": {}, "meta": {k: v for k, v in p0["meta"].items() if not isinstance(v, np.ndarray)}}
    for name, lim in budgets.items():
        tris = decimate_tris_spatial(p0[name], lim)
        # Round to 0.1 mm to shrink JSON size cleanly
        data["parts"][name] = np.round(tris, 1).reshape(-1).tolist()
    with open(out_json, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"Viewer JSON: {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


def verify_bounds_and_boxes(parts: dict):
    print("=== COMPONENT BOUNDS IN FLANGE_LINK FRAME (mm) ===")
    for k in ("flange", "gripper_base", "finger1", "finger2", "ext1", "ext2", "bracket", "cam_body", "cam_bezel"):
        pts = parts[k].reshape(-1, 3)
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        print(f"  {k:13s}: X=[{mn[0]:6.1f},{mx[0]:6.1f}]  Y=[{mn[1]:6.1f},{mx[1]:6.1f}]  Z=[{mn[2]:6.1f},{mx[2]:6.1f}]")

    # Verify camera & bracket coverage inside MoveIt boxes
    b_pts = parts["bracket"].reshape(-1, 3)
    b_ctr = np.array([-0.2, -63.6, 72.5])
    b_half = np.array([36.0, 64.0, 31.0]) / 2.0
    b_in = np.all(np.abs(b_pts - b_ctr) <= b_half + 0.5, axis=1).mean() * 100

    c_pts = np.concatenate([parts["cam_body"], parts["cam_bezel"], parts["cam_lenses"], parts["cam_usbc"]], axis=0).reshape(-1, 3)
    R_cam = rot_x(-45.0)
    c_ctr = np.array([-0.2, -76.6, 86.3])
    c_local = (c_pts - c_ctr) @ R_cam  # rotate into box frame
    c_half = np.array([46.0, 46.0, 27.0]) / 2.0
    c_in = np.all(np.abs(c_local) <= c_half + 0.2, axis=1).mean() * 100
    print(f"  MoveIt bracket_box coverage: {b_in:.1f}% | cam_box (45° OBB) coverage: {c_in:.1f}%")

    # Verify optical axis intersection with jaw centerline (y=0)
    lens = np.array(parts["meta"]["cam_lens_center"])
    ax = np.array(parts["meta"]["cam_optical_axis"])
    t_hit = -lens[1] / ax[1]
    p_hit = lens + ax * t_hit
    print(f"  Gemini 305 lens center: {np.round(lens, 2).tolist()} mm")
    print(f"  Optical axis hits jaw centerline (y=0) at: {np.round(p_hit, 2).tolist()} mm (range={t_hit:.1f} mm)")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = assemble(open_width_mm=60.0)
    verify_bounds_and_boxes(parts)

    # Save individual & full STLs (meters)
    save_binary_stl(OUT_DIR / "gemini305_bracket_45deg.stl", parts["meta"]["brk_local"], 0.001)
    save_binary_stl(OUT_DIR / "gemini305_camera.stl", parts["meta"]["cam_local"], 0.001)
    full = np.concatenate([
        parts[k] for k in ("flange", "gripper_base", "finger1", "finger2", "ext1", "ext2",
                           "bracket", "cam_body", "cam_bezel", "cam_lenses", "cam_usbc")
    ], axis=0)
    save_binary_stl(OUT_DIR / "end_effector_assembled.stl", full, 0.001)
    print(f"Saved STLs to {OUT_DIR} (assembled tris={len(full)})")

    render_4views(parts, OUT_DIR / "end_effector_3d_views.png")
    print(f"Saved render: {OUT_DIR / 'end_effector_3d_views.png'}")
    export_viewer_json(OUT_DIR / "ee_viewer_data.json")

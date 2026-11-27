"""Render cad/out/*.stl to PNG previews (two isometric views and a top view each). Usage: python preview.py [out_dir]"""

import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:300]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode().splitlines() if ln.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84 : 84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3, 3).astype(float)


def render(stl: Path, png: Path) -> None:
    tris = read_stl(stl)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    fig = plt.figure(figsize=(15, 5))
    light = np.array([0.4, -0.5, 0.75])
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(nrm @ (light / np.linalg.norm(light)), 0, 1)
    colors = np.c_[0.95 * shade, 0.55 * shade, 0.15 * shade, np.ones_like(shade)]
    for i, (elev, azim) in enumerate(((25, -60), (15, 150), (90, -90))):  # two isometric, one top view
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolor=(0, 0, 0, 0.08), linewidths=0.2))
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r), ax.set_ylim(c[1] - r, c[1] + r), ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev, azim)
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
    size = hi - lo
    fig.suptitle(f"{stl.stem}  {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm")
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)




def plate_drawing(out: Path) -> Path:
    """2D hole map of the base plate with dimensions (the holes are too small to see in a 3D render)."""
    import parts as P

    fig, ax = plt.subplots(figsize=(11, 7.5))
    x0, x1, hw = P.PLATE_X_MIN, P.PLATE_X_MAX, P.PLATE_HALF_W
    ax.add_patch(plt.Rectangle((x0, -hw), x1 - x0, 2 * hw, fill=False, lw=1.5))
    ax.add_patch(plt.Rectangle((-P.ARM_FOOT / 2, -P.ARM_FOOT / 2), P.ARM_FOOT, P.ARM_FOOT, fill=False, ls="--", color="gray"))
    ax.text(0, -P.ARM_FOOT / 2 - 14, "arm base (outline: TO MEASURE)", ha="center", fontsize=8, color="gray")
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(plt.Circle((sx * P.ARM_HOLE_PITCH / 2, sy * P.ARM_HOLE_PITCH / 2), 5.0, fill=False, color="tab:red"))
            ax.add_patch(plt.Circle((sx * P.ARM_HOLE_PITCH / 2, sy * P.ARM_HOLE_PITCH / 2), 2.75, color="tab:red"))
    pitch = P.ARM_HOLE_PITCH
    ax.annotate(f"4x M5 clearance Ø5.5, c'bore Ø10x6 from below\npitch {pitch:.0f}, square assumed (manual: 70 mm; layout TO MEASURE)", (pitch / 2, pitch / 2), (60, 120), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.add_patch(plt.Rectangle((P.X_FRONT, -P.BOX_W / 2), P.BOX_D, P.BOX_W, fill=False, ls="--", color="tab:green"))
    ax.text(P.X_FRONT + P.BOX_D / 2, 0, "drawer box\n(fronts face the arm)", ha="center", va="center", fontsize=9, color="tab:green")
    for bx, by in P.BLOCKS:
        ax.add_patch(plt.Rectangle((bx - 10, by - 20), 20, 40, fill=False, color="tab:blue"))
        for d in (-10, 10):
            ax.add_patch(plt.Circle((bx, by + d), 2.2, color="tab:blue"))
    ax.text(P.X_FRONT - 10, P.BOX_W / 2 + 30, "2x M4 per corner block", ha="center", fontsize=8, color="tab:blue")
    ax.add_patch(plt.Rectangle((-P.ARM_FOOT / 2 - 35, -20), 20, 40, color="0.8"))
    ax.text(-P.ARM_FOOT / 2 - 25, 28, "cable slot", ha="center", fontsize=8)
    ax.annotate("", (P.X_FRONT, -hw + 25), (0, -hw + 25), arrowprops=dict(arrowstyle="<->"))
    ax.text(P.X_FRONT / 2, -hw + 32, f"X_FRONT = {P.X_FRONT:.0f} (arm centre to drawer fronts)", ha="center", fontsize=9)
    ax.text(x0 + 5, hw - 20, f"plate {x1 - x0:.0f} x {2 * hw:.0f} x {P.PLATE_T:g} mm; arm base centre at (0,0); clamp on the free edges", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 20, x1 + 20), ax.set_ylim(-hw - 20, hw + 20)
    ax.set_xlabel("x (mm, toward the box)"), ax.set_ylabel("y (mm)")
    png = out / "base_plate_holes.png"
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out")
    for stl in sorted(out.glob("*.stl")):
        render(stl, stl.with_suffix(".png"))
        print(stl.with_suffix(".png"))
    sys.path.insert(0, str(Path(__file__).parent))
    print(plate_drawing(out))

"""PiPER-X (agx_gripper) finger extension sleeve. Units mm, finger mesh frame:
tip at y=0, finger runs to -y, pad face z=0, back toward +z. Usage: python build.py"""
import numpy as np, trimesh
from manifold3d import Manifold, OpType
from shapely.geometry import MultiPoint, box
from shapely import affinity

FINGER = trimesh.load('gripper_link1.stl'); FINGER.apply_scale(1000)

L_SLEEVE = 22.0     # sleeve covers y in [-22, 0]
EXT = 50.0          # extension beyond original tip
WALL = 2.0          # sleeve wall (req >= 1.6)
TIP_W, TIP_T = 16.0, 6.0   # extension tip width / thickness
DY = 0.5
SCREW_Y, SCREW_Z, BOSS_R, BOSS_LEN, PILOT_D = -12.0, 4.5, 4.5, 4.0, 2.5


def hull_xz(y):
    s = FINGER.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    pts = np.vstack([d[:, [0, 2]] for d in s.discrete])
    return MultiPoint(pts).convex_hull


# cumulative hull from tip back: cavity at y must pass over every section in [y, 0] while sliding on
ys = np.arange(-0.05, -(L_SLEEVE + 1.0) - DY, -DY)
cum, H = None, []
for y in ys:
    h = hull_xz(y)
    cum = h if cum is None else cum.union(h).convex_hull
    H.append(cum)


def pts3(poly, y):
    xz = np.asarray(poly.exterior.coords)[:-1]
    return np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])


def loft(polys, yvals):
    """union of hulls between consecutive convex sections (exact for convex sections)"""
    parts = [Manifold.hull_points(np.vstack([pts3(a, ya), pts3(b, yb)]))
             for a, b, ya, yb in zip(polys, polys[1:], yvals, yvals[1:])]
    return Manifold.batch_boolean(parts, OpType.Add)


def swept_down(p, depth=6.0):
    return p.union(affinity.translate(p, 0, -depth)).convex_hull


def build(clear):
    bed = box(-100, 0, 100, 100)  # keep z >= 0 (pad plane): never reduces opening
    # cavity: finger hull + clearance, open toward pad side, front end wall at y=+clear
    cav = [swept_down(h.buffer(clear, quad_segs=8)) for h in H]
    cavity = loft([cav[0]] + cav, [clear] + list(ys - 0.0))
    cavity = cavity + loft([cav[-1], cav[-1]], [ys[-1], ys[-1] - 5])  # open back end
    outer = [h.buffer(clear + WALL, quad_segs=8).intersection(bed) for h in H]
    n = int(L_SLEEVE / DY)
    sleeve = loft([outer[0]] + outer[:n + 1], [clear + WALL] + list(ys[:n + 1]))
    # extension: hull of root section and a z-axis cylinder giving a rounded tip
    r = TIP_W / 2
    tipcyl = Manifold.cylinder(TIP_T, r, r, 64).translate([0, EXT + clear - r, 0])
    root = Manifold.hull_points(np.vstack([pts3(outer[0], 0), pts3(outer[0], clear + WALL)]))
    ext = Manifold.batch_hull([root, tipcyl])
    # M3 self-tapping set-screw boss on +x side wall
    half_w = max(abs(x) for x, z in outer[int(-SCREW_Y / DY)].exterior.coords)
    boss = (Manifold.cylinder(half_w + BOSS_LEN, BOSS_R, BOSS_R, 48)
            .rotate([0, 90, 0]).translate([0, SCREW_Y, SCREW_Z]))
    pilot = (Manifold.cylinder(half_w + BOSS_LEN + 10, PILOT_D / 2, PILOT_D / 2, 32)
             .rotate([0, 90, 0]).translate([0, SCREW_Y, SCREW_Z]))
    part = (sleeve + ext + boss) - cavity - pilot
    part = part - Manifold.cube([300, 300, 50]).translate([-150, -150, -50])  # z >= 0
    m = part.to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3].astype(float), m.tri_verts, process=False), part  # process=True merges near verts and breaks manifoldness


def finger_proxy():
    """hull-loft of the real finger sections: a superset of the finger tip for boolean checks"""
    yv = np.arange(-0.0001, -30, -0.25)
    return loft([hull_xz(y if y < -0.01 else -0.01) for y in yv], list(yv))


if __name__ == '__main__':
    proxy = finger_proxy()
    fpts = np.vstack([FINGER.sample(300000), FINGER.vertices])
    fpts = fpts[fpts[:, 1] > -L_SLEEVE - 2]
    for c in (0.15, 0.30):
        tm, part = build(c)
        tag = f'c{int(c * 100):03d}'
        assert tm.is_watertight and tm.is_volume, 'mesh not watertight'
        inter = (part ^ proxy).volume()
        inside = tm.contains(fpts).sum()
        _, dist, _ = trimesh.proximity.closest_point(tm, fpts[::20])
        b = tm.bounds
        print(f'{tag}: watertight={tm.is_watertight} vol={tm.volume:.0f}mm3 bounds={np.round(b, 2).tolist()}')
        print(f'  intersect(vs finger hull-proxy)={inter:.4f}mm3  finger pts inside sleeve={inside}/{len(fpts)}  min gap={dist.min():.3f}mm')
        print(f'  min z={b[0, 2]:.4f} (pad plane 0)  tip y={b[1, 1]:.2f} (nominal +{EXT}+clearance, seated +{EXT})')
        tm.export(f'finger_ext_{tag}.stl')
        tm.export(f'finger_ext_{tag}.3mf')

"""Seeded, free-body bench layouts and a calibrated RGB-D camera (SU-148)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from ddc.sim.grasp_tools import TOOLS, _contact, add_tool
from ddc.sim.scene import SceneConfig, build_spec
from ddc.sim.world import SimWorld

LEVELS = ('sparse', 'medium', 'cluttered')
EYE = (.34, 0., .61)
W, H, FOVY = 640, 480, 52.
FOCAL = H / (2 * math.tan(math.radians(FOVY / 2)))
CALIB = dict(fx=FOCAL, fy=FOCAL, cx=(W-1)/2, cy=(H-1)/2, eye=EYE, table_z=0.)

# Full extents mm, mass g; estimates. Upright rest shapes except for the flat cable.
JUNK = {'paper': ((38, 32, 30), 3), 'notes': ((70, 54, 9), 23),
        'charge_cable': ((102, 37, 6), 14), 'screw': ((6, 6, 12), 2),
        'cup': ((65, 65, 72), 90), 'phone': ((125, 62, 9), 145)}
COLORS = {'paper': (.92,.90,.84), 'notes': (.90,.73,.20), 'charge_cable': (.20,.19,.21),
          'screw': (.43,.45,.46), 'cup': (.24,.50,.68), 'phone': (.12,.14,.17)}


def add_junk(spec, key, name, xy, yaw, bottom):
    dims, mass = JUNK[key]
    a,b,c = np.asarray(dims)/2000
    body = spec.worldbody.add_body(name=name, pos=(*xy,bottom+c+.0001),
                                   quat=(math.cos(yaw/2),0,0,math.sin(yaw/2)))
    body.add_freejoint(name=name+'_free')
    G = mj.mjtGeom
    parts = []
    def part(kind, size, pos=(0,0,0), **kw):
        parts.append(dict(type=kind,size=size,pos=pos,**kw))
    if key == 'paper':
        part(G.mjGEOM_ELLIPSOID,(a,b,c)); part(G.mjGEOM_ELLIPSOID,(a*.65,b*.7,c*.72),(a*.28,b*.25,c*.15))
    elif key == 'screw':
        part(G.mjGEOM_CYLINDER,(a, .0012, 0),(0,0,-c+.0012)); part(G.mjGEOM_CYLINDER,(.0015,c-.0012,0),(0,0,.0012))
    elif key == 'cup':
        part(G.mjGEOM_CYLINDER,(a,.002,0),(0,0,-c+.002))
        for i in range(16):
            t = math.tau*i/16
            part(G.mjGEOM_BOX,(.0017,a*math.sin(math.pi/16),c),((a-.0017)*math.cos(t),(a-.0017)*math.sin(t),0),quat=(math.cos(t/2),0,0,math.sin(t/2)))
    elif key == 'charge_cable':
        # A rigid U-shaped coil proxy, including both plug housings; not a flexibility test.
        pts = [(-a+.012,-b+.002),(.024,-b+.002)] + [(.024+(b-.002)*math.sin(i*math.pi/8),-(b-.002)*math.cos(i*math.pi/8)) for i in range(1,9)] + [(-a+.012,b-.002)]
        for p,q in zip(pts,pts[1:]):
            part(G.mjGEOM_CAPSULE,(.002,0,0),fromto=(*p,0,*q,0)); parts[-1].pop('pos')
        for y in (-b+.004,b-.004): part(G.mjGEOM_BOX,(.006,.004,c),(-a+.006,y,0))
    else:
        part(G.mjGEOM_BOX,(a,b,c))
    for i,kw in enumerate(parts):
        body.add_geom(name=f'{name}_{i}',rgba=(*COLORS[key],1),mass=mass/1000/len(parts),**kw,**_contact(False))


@dataclass
class Layout:
    sim: SimWorld
    groups: dict  # logical item -> array of geom IDs; for scoring only
    grips: tuple  # scoring only
    target: str


def create(level, target, seed):
    rng = np.random.default_rng(seed)
    n = LEVELS.index(level)
    rigid = [t for t in TOOLS if t not in (target,'dupont_bundle','dupont_wire')]
    others = list(rng.choice(rigid, 1 if n==0 else len(rigid), replace=False))
    if n==2:
        others = [t for t in TOOLS if t != target]
    count = int(rng.integers((5,10,15)[n],(7,13,21)[n]))
    junk = list(rng.permutation(list(JUNK)))
    keys = [target,*others] + (junk*3)[:count-1-len(others)]
    # A shuffled 4x5 work area. Tight rows, random pose, staged dropping when bounds
    # overlap. The requested object is not bound to a known slot or yaw.
    cells = np.array([(x,y) for x in (.18,.28,.38,.48) for y in (-.20,-.10,0.,.10,.20)])
    rng.shuffle(cells)
    cfg = SceneConfig(objects=[],wrist_camera_geom=True)
    spec = build_spec(cfg)
    spec.worldbody.add_camera(name='bench_rgbd', pos=EYE, quat=(1,0,0,0), fovy=FOVY)
    boxes, prefixes = [], {}
    for i,key in enumerate(keys):
        xy = cells[i] + rng.uniform(-.012,.012,2)
        yaw = rng.uniform(-math.pi,math.pi)
        dims = (TOOLS[key].dimensions_mm if key in TOOLS else JUNK[key][0])
        if key.startswith('dupont'): dims=(130,76 if key.endswith('bundle') else 30,3)
        extent = abs(np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])) @ (np.array(dims[:2])/2000)
        # Place a lightweight object partly over another in the dense layout before release.
        if n==2 and i==len(others)+1 and key not in ('cup','phone'):
            xy = boxes[0][0] + .58*boxes[0][1]
        bottom = max((z for p,e,z in boxes if np.all(abs(xy-p)<extent+e+.003)),default=0.)
        boxes.append((xy,extent,bottom+dims[2]/1000+.002))
        if i==0:
            grips=add_tool(spec,key,xy,bottom,yaw); prefixes[target]='payload_'
        elif key in TOOLS:
            child=mj.MjSpec(); add_tool(child,key,xy,bottom,yaw)
            prefix=f'other_{key}_'; spec.attach(child,prefix=prefix,frame=spec.worldbody.add_frame()); prefixes[key]=prefix
        else:
            name=f'junk_{key}_{i}'; add_junk(spec,key,name,xy,yaw,bottom); prefixes[name]=name+'_'
    sim=SimWorld(cfg,spec=spec,gripper_width=.080)
    groups={name:np.array([g for g in range(sim.model.ngeom) if sim.model.geom(g).name.startswith(prefix)],dtype=int) for name,prefix in prefixes.items()}
    if len(groups)!=count or any(len(g)==0 for g in groups.values()): raise RuntimeError('scene identity mismatch')
    sim.settle(.65)
    return Layout(sim,groups,grips,target)


class Camera:
    def __init__(self, sim):
        self.sim=sim
        self.renderer=mj.Renderer(sim.model,H,W)

    def capture(self):
        r=self.renderer; r.update_scene(self.sim.data,camera='bench_rgbd')
        rgb=r.render().copy(); r.enable_depth_rendering()
        try: depth=r.render().copy()
        finally: r.disable_depth_rendering()
        return rgb,depth

    def labels(self):
        # Evaluation-only: rendered separately, never passed to a detector or controller.
        r=self.renderer; r.update_scene(self.sim.data,camera='bench_rgbd'); r.enable_segmentation_rendering()
        try: seg=r.render().copy()
        finally: r.disable_segmentation_rendering()
        return np.where(seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM,seg[:,:,0],-1)

    def close(self): self.renderer.close()

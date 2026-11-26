"""Render the four-panel drawer illustration in docs/img/drawer-sim.png: uv run python scripts/render_drawer_sim.py docs/img/drawer-sim.png"""
import sys, numpy as np, mujoco, cv2
from pathlib import Path
from ddc import poses
from ddc.drawers import DrawerBox, DrawerSkills, Inventory, play_keys
from ddc.perception import ColorDetector
from ddc.sim.drawer_plan import Planner
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld
from ddc.skills import Skills
D = "r1c1"; box = DrawerBox(); pl = Planner(box); res = pl.best(D); pick, _ = pl.plan_pick(D)
p = pl.pick_spot[D].copy(); p[0] += box.max_pull
blk = SimObject("red_block", "box", (0.015,)*3, (0.85,0.15,0.15,1), (p[0], p[1]), z=p[2])
w = SimWorld(SceneConfig(objects=[blk], drawer_box=box, wrist_camera_geom=True)); w.settle(0.3)
sk = Skills(w.arm, w.cameras["overhead"], np.eye(4), ColorDetector(), poses=poses.load(Path("/nonexistent.json")))
r = mujoco.Renderer(w.model, 600, 900)
cam = mujoco.MjvCamera(); cam.lookat[:] = [0.36, 0.12, 0.08]; cam.distance = 0.75; cam.azimuth = 35; cam.elevation = -28
shots = []
def snap(label):
    r.update_scene(w.data, cam); img = r.render().copy()
    cv2.putText(img, label, (560, 580), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2); shots.append(img)
kk = res.open_keys
w.arm.move_j(kk[0][:6]); w.arm.set_gripper(kk[0][6]); w.arm.move_j(kk[1][:6]); w.arm.set_gripper(0.0); snap("1 pinch tab")
play_keys(w.arm, kk[2:9]); snap("2 pulling")
play_keys(w.arm, kk[9:]); sk.go_pose("ready")
play_keys(w.arm, pick[:3]); snap("3 pick in drawer (tilt 15)")
play_keys(w.arm, pick[3:]); snap("4 lifted")
img = np.vstack([np.hstack(shots[:2]), np.hstack(shots[2:])])
cv2.imwrite(sys.argv[1], cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); print(img.shape)

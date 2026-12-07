"""Search a ready pose (camera looking forward) and test 6-direction step planning from it. Plan only, no CAN."""
import sys, time, json, itertools, math
sys.path.insert(0, "/root/agx_arm_ws/palm_servo")
import numpy as np, rclpy
from sensor_msgs.msg import JointState
from plan_palm import PalmPlanner, JOINTS
class Stub:
    completed = 0
    def execute(self, traj, sample, report): return dict(report, state="ok")
rclpy.init()
p = PalmPlanner(execute=False); p.execution = Stub()
t0 = time.time()
while (not p.plans.service_is_ready() or not p.fk.service_is_ready()) and time.time()-t0 < 8:
    rclpy.spin_once(p, timeout_sec=.05)
def js(q):
    m = JointState(name=list(JOINTS), position=[float(x) for x in q], velocity=[0.]*6)
    m.header.stamp = p.get_clock().now().to_msg(); return m
cands = []
for j2, j3 in itertools.product(np.radians(np.arange(20, 121, 10)), np.radians(np.arange(-140, -19, 10))):
    for j5 in np.radians(np.arange(-85, 86, 5)):
        q = [0, j2, j3, 0, j5, 0]
        pos, rot = p.flange(js(q))
        cam = pos + rot.apply(p.camera[:3, 3]); axis = rot.apply(p.camera[:3, 2])
        if axis[0] > .94 and .15 < cam[2] < .45 and .12 < cam[0] < .45:
            margin = min(j2, math.pi-j2, -j3, j3+2.967, 1.553-abs(j5))
            cands.append((-margin, q, cam, axis))
cands.sort(key=lambda c: c[0])
print("candidates", len(cands), flush=True)
dirs = {"+x":[.05,0,.35],"-x":[-.05,0,.35],"+y":[0,.05,.35],"-y":[0,-.05,.35],"far":[0,0,.40],"near":[0,0,.30]}
for neg, q, cam, axis in cands[:8]:
    res = {}
    for k, c in dirs.items():
        p.step_m = .025; p.states.clear(); p.states.append(js(q))
        s = {"stamp": time.time(), "camera_m": c, "base_m": [0,0,0]}
        try: r = p.plan(s)
        except Exception as e: r = {"state": repr(e)}
        d = r.get("duration_s")
        res[k] = r["state"] + ("" if d is None else "/%.1fs" % d)
    print(json.dumps({"q_deg": np.round(np.degrees(q),1).tolist(), "margin_deg": round(math.degrees(-neg),1), "cam_m": np.round(cam,3).tolist(), "axis": np.round(axis,2).tolist(), **res}), flush=True)
p.destroy_node(); rclpy.try_shutdown()

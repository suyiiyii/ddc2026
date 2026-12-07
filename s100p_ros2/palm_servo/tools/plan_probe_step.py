"""Plan-only probe with the execute-mode 25 mm step limit; execution is stubbed (no CAN)."""
import sys, time, json
sys.path.insert(0, "/root/agx_arm_ws/palm_servo")
import rclpy
from plan_palm import PalmPlanner
class Stub:
    completed = 0
    def execute(self, traj, sample, report): return dict(report, state="would_execute")
rclpy.init()
p = PalmPlanner(execute=False); p.execution = Stub()
t0 = time.time()
while (len(p.states) < 5 or not p.cartesian.service_is_ready()) and time.time() - t0 < 8:
    rclpy.spin_once(p, timeout_sec=.05)
cases = [[.05,0,.35],[-.05,0,.35],[0,.05,.35],[0,-.05,.35],[0,0,.40],[0,0,.30],[-.7,.35,.87]]
for cam in cases:
    p.step_m = .025
    for _ in range(5): rclpy.spin_once(p, timeout_sec=.02)
    s = {"stamp": p.states[-1].header.stamp.sec + p.states[-1].header.stamp.nanosec*1e-9, "camera_m": cam, "base_m": [0,0,0]}
    a = time.monotonic()
    try: r = p.plan(s)
    except Exception as e: r = {"state": "exception", "detail": repr(e)}
    r = {k: v for k, v in r.items() if k in ("state","detail","moveit_code","residual_mm","duration_s")}
    print(json.dumps(dict(camera_m=cam, plan_s=round(time.monotonic()-a,2), step_mm=round(p.step_m*1000,1), **r)))
p.destroy_node(); rclpy.try_shutdown()

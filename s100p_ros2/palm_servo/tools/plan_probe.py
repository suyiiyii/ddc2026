"""Plan-only probe: feed synthetic palm samples to PalmPlanner (no execution, no CAN)."""
import sys, time, json
sys.path.insert(0, "/root/agx_arm_ws/palm_servo")
import rclpy
from plan_palm import PalmPlanner
rclpy.init()
p = PalmPlanner(execute=False)
t0 = time.time()
while len(p.states) < 5 and time.time() - t0 < 5:
    rclpy.spin_once(p, timeout_sec=.05)
for _ in range(50):
    if p.fk.service_is_ready() and p.plans.service_is_ready(): break
    rclpy.spin_once(p, timeout_sec=.1)
cases = [[0.0, 0.0, 0.40], [0.03, 0.0, 0.35], [0.0, 0.03, 0.35], [-0.03, -0.02, 0.38], [0.0, 0.0, 0.30]]
for cam in cases:
    for _ in range(5): rclpy.spin_once(p, timeout_sec=.02)
    s = {"stamp": p.states[-1].header.stamp.sec + p.states[-1].header.stamp.nanosec*1e-9, "camera_m": cam}
    a = time.monotonic()
    try:
        r = p.plan(s)
    except Exception as e:
        r = {"state": "exception", "detail": repr(e)}
    r = {k: v for k, v in r.items() if k in ("state","detail","moveit_code","residual_mm","waypoints","duration_s","target_base_m")}
    print(json.dumps(dict(camera_m=cam, plan_s=round(time.monotonic()-a,2), **r)))
p.destroy_node(); rclpy.try_shutdown()

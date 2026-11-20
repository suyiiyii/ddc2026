"""Generate the MuJoCo model of PiPER-X + AgileX two-finger gripper from the vendor URDF.

Source: https://github.com/agilexrobotics/agx_arm_urdf (MIT), files
``piper_x/urdf/piper_x_description.urdf`` and ``piper_x/urdf/piper_x_with_gripper_description.xacro``.
The xacro only includes the arm URDF and appends flange/gripper links, so it is merged by hand here
instead of pulling in ROS xacro.

Usage::

    uv run python -m ddc.sim.build_model --urdf-repo vendor/agx_arm_urdf

Writes ``assets/sim/piper_x/piper_x.xml`` plus the STL meshes it references. The output is committed;
rerun only when the vendor URDF changes.
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "assets" / "sim" / "piper_x"

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
# Position-servo gains. The real arm runs its own trajectory smoothing; in sim we interpolate in
# SimArm, so these only need to track a slowly moving setpoint stiffly without oscillating.
ARM_KP = [200, 200, 150, 60, 40, 20]
ARM_KV = [20, 20, 15, 6, 4, 2]
FINGER = "gripper_joint1"  # 0..0.05 m, opening width = 2 * q
FINGER_MIRROR = "gripper_joint2"  # -0.05..0, mirrors FINGER


def merged_urdf(repo: Path) -> str:
    arm = ET.parse(repo / "piper_x/urdf/piper_x_description.urdf").getroot()
    grip = ET.parse(repo / "piper_x/urdf/piper_x_with_gripper_description.xacro").getroot()

    for child in grip:
        if child.tag.endswith("include"):
            continue
        arm.append(child)

    # Drop the dummy world link (MuJoCo's worldbody plays that role) and the zero-mass virtual
    # "gripper" joint, which only exists to drive the two finger joints through URDF <mimic>.
    for tag, name in (("joint", "world_to_base_link"), ("link", "world"), ("joint", "gripper"), ("link", "gripper_link")):
        for el in arm.findall(tag):
            if el.get("name") == name:
                arm.remove(el)

    for link in arm.findall("link"):
        # MuJoCo cannot read .dae; the collision STLs are the same geometry, so render those.
        for vis in link.findall("visual"):
            link.remove(vis)
        for mesh in link.iter("mesh"):
            mesh.set("filename", Path(mesh.get("filename")).name)
    for joint in arm.findall("joint"):
        for mimic in joint.findall("mimic"):
            joint.remove(mimic)

    mj = ET.SubElement(arm, "mujoco")
    ET.SubElement(mj, "compiler", meshdir="meshes", balanceinertia="true", discardvisual="false", fusestatic="true")
    return ET.tostring(arm, encoding="unicode")


def build(repo: Path) -> Path:
    mesh_out = OUT_DIR / "meshes"
    mesh_out.mkdir(parents=True, exist_ok=True)
    for src in [*sorted((repo / "piper_x/meshes").glob("*.stl")), *sorted((repo / "agx_gripper/meshes").glob("*.stl"))]:
        shutil.copy2(src, mesh_out / src.name)
    shutil.copy2(repo / "LICENSE", OUT_DIR / "LICENSE")

    urdf = merged_urdf(repo)
    tmp = OUT_DIR / "_merged.urdf"
    tmp.write_text(urdf)
    try:
        spec = mujoco.MjSpec.from_file(str(tmp))
    finally:
        tmp.unlink()

    spec.modelname = "piper_x"
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10

    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1  # the real controller compensates gravity too

    for name in ARM_JOINTS:
        j = spec.joint(name)
        j.armature = 0.01
        j.damping = [1.0, 0, 0]
        j.frictionloss = 0.1
    for name in (FINGER, FINGER_MIRROR):
        j = spec.joint(name)
        j.armature = 0.001
        j.damping = [0.5, 0, 0]

    # Base mesh is fused into the world body; its convex hull overlaps link1's, which would jam joint1
    # (same exclusion as the MuJoCo Menagerie PiPER model).
    spec.add_exclude(bodyname1="world", bodyname2="link1")
    # link5 is a short wrist link, so the convex hulls of link4 and link6 overlap in most wrist poses
    # (860 of 2000 random samples) although the real parts cannot touch.
    spec.add_exclude(bodyname1="link4", bodyname2="link6")

    eq = spec.add_equality()
    eq.type = mujoco.mjtEq.mjEQ_JOINT
    eq.name1 = FINGER_MIRROR
    eq.name2 = FINGER
    eq.data[:5] = [0, -1, 0, 0, 0]  # q_mirror = -q_finger

    for name, kp, kv in zip(ARM_JOINTS, ARM_KP, ARM_KV):
        j = spec.joint(name)
        act = spec.add_actuator()
        act.name = name
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=kp, kv=kv)
        act.ctrllimited = 1
        act.ctrlrange = j.range
        act.forcelimited = 1
        act.forcerange = [-100, 100]
    act = spec.add_actuator()
    act.name = "gripper"
    act.target = FINGER
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.set_to_position(kp=200, kv=10)
    act.ctrllimited = 1
    act.ctrlrange = spec.joint(FINGER).range
    act.forcelimited = 1
    act.forcerange = [-10, 10]

    # Flange frame = link6 origin (flange_joint is identity in the vendor xacro), which is the frame
    # pyAgxArm reports as the flange pose and move_p() targets.
    spec.body("link6").add_site(name="flange", size=[0.005, 0, 0], rgba=[1, 0, 0, 1], group=4)

    spec.compile()
    xml = spec.to_xml()
    out = OUT_DIR / "piper_x.xml"
    header = (
        "<!-- GENERATED by src/ddc/sim/build_model.py from agilexrobotics/agx_arm_urdf "
        f"({_git_rev(repo)}). Do not edit by hand. -->\n"
    )
    out.write_text(header + xml)
    return out


def _git_rev(repo: Path) -> str:
    head = repo / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return (repo / ".git" / ref.split()[1]).read_text().strip()[:12]
        return ref[:12]
    except OSError:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--urdf-repo", type=Path, default=REPO_ROOT / "vendor" / "agx_arm_urdf")
    args = ap.parse_args()
    print(build(args.urdf_repo))


if __name__ == "__main__":
    main()

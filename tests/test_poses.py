import numpy as np
import pytest

from ddc import poses, robot


class FakeArm:
    def __init__(self, traj):
        self.traj, self.i, self.moves = traj, 0, []

    def joint_angles(self):
        q = self.traj[min(self.i, len(self.traj) - 1)]
        self.i += 1
        return np.array(q, float)

    def move_j(self, q):
        self.moves.append(np.array(q))
        return True


def test_record_path_keeps_only_real_motion(tmp_path):
    still = [0.0] * 6
    traj = [still] * 5 + [[0.03, 0, 0, 0, 0, 0], [0.06, 0, 0, 0, 0, 0], [0.2, 0, 0, 0, 0, 0]] + [[0.2, 0, 0, 0, 0, 0]] * 5
    t = iter(range(100))
    pts = poses.record_path(FakeArm(traj), seconds=10, clock=lambda: next(t), sleep=lambda s: None)
    assert [p[0] for p in pts] == [0.0, 0.06, 0.2]
    poses.save_path("wave", pts, tmp_path / "r.json")
    loaded = poses.load_paths(tmp_path / "r.json")["wave"]
    arm = FakeArm([still])
    assert poses.play_path(arm, loaded) and len(arm.moves) == 3


def test_save_path_validates(tmp_path):
    with pytest.raises(ValueError):
        poses.save_path("x", [[0.0] * 6], tmp_path / "r.json")
    bad = robot.JOINT_LIMITS[:, 1] + 0.1
    with pytest.raises(ValueError):
        poses.save_path("x", [[0.0] * 6, bad.tolist()], tmp_path / "r.json")

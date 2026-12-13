"""Unitree H1 humanoid locomotion environment."""

from envs.menagerie import scene
import numpy as np
from envs.base_env import BaseLocomotionEnv

H1_JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
    "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
    "right_knee", "right_ankle",
    "torso",
]

H1_DEFAULT_POSE = np.array([
    0.0, 0.0, 0.98,
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -0.4, 0.8, -0.4,
    0.0, 0.0, -0.4, 0.8, -0.4,
    0.0,
])

class H1Env(BaseLocomotionEnv):
    """Unitree H1 humanoid — forward walking task."""

    def __init__(self, **kwargs):
        self._model_path = scene("h1")
        super().__init__(**kwargs)

    def _get_model_path(self) -> str:
        return self._model_path

    def _get_joint_names(self):
        return H1_JOINT_NAMES

    def _get_default_pose(self) -> np.ndarray:
        return H1_DEFAULT_POSE.copy()

    def _get_min_base_height(self) -> float:
        return 0.4

    def _compute_reward(self) -> float:
        import mujoco
        vx = self._data.qvel[0]
        vel_reward = 1.0 - abs(vx - self.command_vel[0])
        base_quat = self._data.qpos[3:7]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, base_quat)
        upright = rot.reshape(3, 3)[2, 2]
        energy = -0.001 * np.sum(self._data.actuator_force ** 2)
        return vel_reward + 0.5 * upright + energy + 1.0

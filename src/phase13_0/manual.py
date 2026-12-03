"""Live driving inputs and body-relative observations for a freely steered robot."""
import numpy as np

from ..phase12_3.environment import BalanceEnv
from ..phase12_5a_terrain.evaluation import TerrainBalance


GROUND_STATES = frozenset(("FOUR_WHEEL_REST", "FOUR_WHEEL_DRIVE", "FOUR_WHEEL_STOP"))
MANUAL_KEYS = {"w": "forward", "up": "forward", "s": "reverse", "down": "reverse",
               "a": "left", "left": "left", "d": "right", "right": "right"}
GROUND_SPEED = .60
GROUND_CONTROLLER = "wheel-speed-control"
MANUAL_YAW_RATE = .32


class BodyAxes:
    def _orientation(self):
        pitch, _, _, roll, _, _ = super()._orientation()
        robot = self.robot
        axis = robot.data.xmat[robot.base].reshape(3, 3)[:2, 0]
        forward = axis / max(np.linalg.norm(axis), 1.e-12)
        lateral = np.array([-forward[1], forward[0]])
        omega_x, omega_y, omega_z, vx, vy, _ = robot.velocity("chassis")
        omega_horizontal = np.array([omega_x, omega_y])
        forward_rate = float(omega_horizontal @ forward)
        pitch_rate = float(omega_horizontal @ lateral)
        yaw_rate = omega_z + np.tan(pitch) * forward_rate
        return (pitch, pitch_rate, float(np.array([vx, vy]) @ forward),
                roll, forward_rate / max(np.cos(pitch), 1.e-6), yaw_rate)


class DriveBalance(BodyAxes, BalanceEnv):
    pass


class DriveTerrain(BodyAxes, TerrainBalance):
    pass

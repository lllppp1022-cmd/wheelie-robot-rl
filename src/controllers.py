"""Classical local feedback through the longitudinal velocity-command interface."""
import numpy as np

from .physics import Robot


def design_feedback(p, drive, angle, variant="planar"):
    r = Robot(p, drive, variant)

    def transition(state, command):
        pitch, rate, speed = state
        r.reset(pitch=angle+pitch, pitch_rate=rate, speed=speed)
        r.control_step(command)
        return r.pitch_state() - np.array([angle, 0., 0.])

    zero = np.zeros(3)
    eye = np.eye(3)
    eps = 0.003
    A = np.column_stack([(transition(eps*u, 0.)-transition(-eps*u, 0.))/(2*eps) for u in eye])
    B = ((transition(zero, eps) - transition(zero, -eps))/(2*eps)).reshape(3, 1)
    ctrb = np.hstack((B, A @ B, A @ A @ B))
    Q = np.diag([220., 4., 3.])
    R = np.array([[1.]])
    cost = Q.copy()
    for _ in range(3000):
        gain = np.linalg.solve(R+B.T @ cost @ B, B.T @ cost @ A)
        next_cost = Q + A.T @ cost @ (A - B @ gain)
        if np.max(abs(next_cost - cost)) < 1e-8:
            break
        cost = next_cost
    gain = gain[0]
    bias = transition(zero, 0.)
    return gain, {"A": A.tolist(), "B": B.tolist(), "gain": gain.tolist(),
                  "delta": eps, "controllability_rank": int(np.linalg.matrix_rank(ctrb)),
                  "controllability_singular_values": np.linalg.svd(ctrb, compute_uv=False).tolist(),
                  "open_eigenvalue_magnitudes": abs(np.linalg.eigvals(A)).tolist(),
                  "closed_eigenvalue_magnitudes": abs(np.linalg.eigvals(A-B @ gain[None])).tolist(),
                  "zero_command_offset_per_step": bias.tolist()}


def feedback(robot, equilibrium_angle, gain):
    error = robot.pitch_state() - [equilibrium_angle, 0., 0.]
    return float(np.clip(-gain @ error, -1., 1.))

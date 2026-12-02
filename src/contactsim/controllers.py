"""Controllers: ``tau = controller(t, q, v)``.

:class:`TrotController` is a simple stand-in for the MPC of the paper
(Léziart et al., ref. [96]): a trotting gait generated in the feet space,
mapped to joint references by inverse kinematics and tracked by a joint PD
with a static gravity feedforward. A Raibert-like rule on the touchdown
position closes the loop on the base velocity.

It is stateful (gait phase, touchdown positions): create one per rollout.
"""

from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from contactsim.scene import Scene

GRAVITY = 9.81


def yaw_rotation(R: np.ndarray) -> np.ndarray:
    """Rotation about z with the same heading as ``R``."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class TrotController:
    """Trot for a quadruped whose contact frames are its four feet.

    Feet order is ``scene.contact_frames``; diagonal pairs are (0, 3) and
    (1, 2) (FL-HR and FR-HL for Solo).

    Attributes:
        scene: the robot (only its model and feet frames are used).
        v_target: target forward velocity of the base (m/s).
        ramp: time to ramp the commanded velocity from 0 to ``v_target`` (s).
        t_start: standing time before the first step (s).
        period: gait period (s); each foot swings during half of it.
        step_height: apex of the swing (m).
        raibert_gain: touchdown offset per m/s of velocity error (s).
        integral_gain: integral action on the velocity error (1/s): the
            stance feet move backward at ``v_cmd + integral`` instead of
            ``v_cmd``, which removes the static tracking error.
        kp, kd: joint PD gains.
    """

    scene: Scene
    v_target: float = 0.3
    ramp: float = 1.0
    t_start: float = 0.3
    period: float = 0.3
    step_height: float = 0.05
    raibert_gain: float = 0.05
    integral_gain: float = 2.0
    kp: float = 5.0
    kd: float = 0.15
    ik_iterations: int = 3
    _ik_data: pin.Data = field(init=False, repr=False)
    _p_nominal: np.ndarray = field(init=False, repr=False)
    _q_ref: np.ndarray = field(init=False, repr=False)
    _swing: list = field(init=False, repr=False)
    _start: np.ndarray = field(init=False, repr=False)
    _t_phase: np.ndarray = field(init=False, repr=False)
    _current: np.ndarray = field(init=False, repr=False)
    _t_prev: float | None = field(init=False, repr=False)
    _integral: np.ndarray = field(init=False, repr=False)
    _mass: float = field(init=False, repr=False)

    def __post_init__(self):
        model, q0 = self.scene.model, self.scene.q0
        self._ik_data = model.createData()
        self._mass = sum(inertia.mass for inertia in model.inertias)
        # nominal feet positions in the base frame, from the initial configuration
        pin.framesForwardKinematics(model, self._ik_data, self._fixed_base(q0[7:]))
        self._p_nominal = np.array(
            [self._ik_data.oMf[fid].translation for fid in self.scene.frame_ids]
        )
        self._q_ref = q0[7:].copy()
        self._swing = [False] * 4
        self._start = np.zeros((4, 2))  # horizontal offset at the start of the phase
        self._t_phase = np.zeros(4)  # time at the start of the phase
        self._current = np.zeros((4, 2))  # last horizontal offsets
        self._t_prev = None
        self._integral = np.zeros(2)

    # --- gait -------------------------------------------------------------------

    def _fixed_base(self, q_joints):
        return np.concatenate([np.zeros(3), [0.0, 0.0, 0.0, 1.0], q_joints])

    def command(self, t: float) -> float:
        """Commanded forward velocity at time ``t``."""
        if t < self.t_start:
            return 0.0
        return self.v_target * min(1.0, (t - self.t_start) / self.ramp)

    def _in_swing(self, t, leg):
        if t < self.t_start:
            return False
        phase = ((t - self.t_start) / self.period + (0.0 if leg in (0, 3) else 0.5)) % 1.0
        return phase < 0.5

    def _feet_offsets(self, t, v_meas, dt):
        """Horizontal and vertical offsets of the feet (yaw frame) w.r.t. nominal."""
        v_cmd = np.array([self.command(t), 0.0])
        if t >= self.t_start:
            self._integral += self.integral_gain * (v_cmd - v_meas) * dt
        v_stance = v_cmd + self._integral
        t_stance = 0.5 * self.period
        offsets = np.zeros((4, 3))
        for leg in range(4):
            swing = self._in_swing(t, leg)
            if swing != self._swing[leg]:  # phase change: store where it starts
                self._start[leg] = self._current[leg]
                self._t_phase[leg] = t
                self._swing[leg] = swing
            tau = t - self._t_phase[leg]
            if swing:
                s = min(1.0, tau / (0.5 * self.period))
                land = 0.5 * v_stance * t_stance + self.raibert_gain * (v_meas - v_cmd)
                blend = 0.5 * (1.0 - np.cos(np.pi * s))
                offsets[leg, :2] = (1.0 - blend) * self._start[leg] + blend * land
                offsets[leg, 2] = self.step_height * np.sin(np.pi * s)
            else:
                offsets[leg, :2] = self._start[leg] - v_stance * tau
        self._current = offsets[:, :2].copy()
        return offsets

    # --- inverse kinematics ------------------------------------------------------

    def _inverse_kinematics(self, targets):
        """Joint configuration placing each foot at ``targets`` (base frame)."""
        model, data = self.scene.model, self._ik_data
        q = self._q_ref.copy()
        for _ in range(self.ik_iterations):
            qf = self._fixed_base(q)
            pin.framesForwardKinematics(model, data, qf)
            pin.computeJointJacobians(model, data, qf)
            for leg, fid in enumerate(self.scene.frame_ids):
                cols = slice(6 + 3 * leg, 9 + 3 * leg)
                J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:3, cols]
                err = targets[leg] - data.oMf[fid].translation
                q[3 * leg : 3 * leg + 3] += np.linalg.solve(J.T @ J + 1e-6 * np.eye(3), J.T @ err)
        return q

    # --- control law -------------------------------------------------------------

    def __call__(self, t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        model, data = self.scene.model, self._ik_data
        R = pin.Quaternion(q[3:7]).toRotationMatrix()
        R_yaw = yaw_rotation(R)
        v_world = R @ v[:3]
        v_meas = (R_yaw.T @ v_world)[:2]

        # feet targets in the base frame: the nominal stance is fixed to the
        # body (stance legs then resist roll and pitch like a rigid stand),
        # the gait offsets are expressed in the heading frame
        dt = 0.0 if self._t_prev is None else t - self._t_prev
        offsets = self._feet_offsets(t, v_meas, dt)
        targets = self._p_nominal + (R.T @ R_yaw @ offsets.T).T
        q_ref = self._inverse_kinematics(targets)
        dq_ref = (q_ref - self._q_ref) / dt if dt > 0.0 else np.zeros(12)
        self._q_ref, self._t_prev = q_ref, t

        # static feedforward: stance feet share the weight
        stance = [leg for leg in range(4) if not self._swing[leg]]
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        tau_ff = pin.computeGeneralizedGravity(model, data, q)[6:].copy()
        force = np.array([0.0, 0.0, self._mass * GRAVITY / max(len(stance), 1)])
        for leg in stance:
            J = pin.getFrameJacobian(model, data, self.scene.frame_ids[leg], pin.LOCAL_WORLD_ALIGNED)
            tau_ff -= J[:3, 6:].T @ force

        tau = np.zeros(model.nv)
        tau[6:] = self.kp * (q_ref - q[7:]) + self.kd * (dq_ref - v[6:]) + tau_ff
        limit = model.effortLimit[6:]
        tau[6:] = np.clip(tau[6:], -limit, limit)
        return tau

from __future__ import annotations
import numpy as np

from ..params import RotorParams


def flapping_state_derivative(
    p: RotorParams,
    beta: np.ndarray,
    beta_dot: np.ndarray,
    cmd: dict,
    omega_body: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Second-order flapping dynamics.

    beta:     [beta0, beta1c, beta1s]
    beta_dot: time-derivatives of beta

    Returns (beta_dot, beta_ddot).
    """
    beta = np.asarray(beta, dtype=float).reshape(3)
    beta_dot = np.asarray(beta_dot, dtype=float).reshape(3)

    # Commands -> target first-harmonic flapping (simple mapping)
    cyclic_lon = float(cmd.get("cyclic_lon", 0.0))
    cyclic_lat = float(cmd.get("cyclic_lat", 0.0))

    beta_cmd = np.zeros(3, dtype=float)
    beta_cmd[1] = 0.6 * np.clip(cyclic_lon, -1.0, 1.0) * p.theta_cyclic_max
    beta_cmd[2] = 0.6 * np.clip(cyclic_lat, -1.0, 1.0) * p.theta_cyclic_max

    wn = p.beta_wn
    zeta = p.beta_zeta

    # Body-rate coupling: flapping "follows" body rates with some cross-coupling.
    # (A pragmatic RC-scale approximation.)
    p_rate, q_rate, r_rate = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    coupling = np.array([
        0.0,
        -0.7 * q_rate,
        -0.7 * p_rate
    ], dtype=float)

    beta_ddot = -2.0 * zeta * wn * beta_dot - (wn ** 2) * (beta - beta_cmd) + coupling

    return beta_dot, beta_ddot

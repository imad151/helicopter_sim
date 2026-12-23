from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..params import TailRotorParams
from .inflow import solve_coupled_inflow


@dataclass
class TailRotorOutputs:
    F_b: np.ndarray
    M_b: np.ndarray
    T: float
    Q: float
    inflow: float
    Ct: float
    Cq: float


def _thrust_coeff(p: TailRotorParams, theta: float, mu: float, lam: float) -> float:
    sigma = p.Nb * p.c / (np.pi * p.R)
    Ct = (sigma * p.a / 2.0) * (theta * (1.0 / 3.0 + 0.5 * mu * mu) - 0.5 * lam)
    return Ct


def _torque_coeff(p: TailRotorParams, Ct: float, mu: float, lam: float) -> float:
    sigma = p.Nb * p.c / (np.pi * p.R)
    Cq_profile = (sigma * p.cd0 / 8.0) * (1.0 + 4.65 * mu * mu)
    Cq_induced = p.e_induced * lam * Ct
    return Cq_profile + Cq_induced


def tail_rotor_forces_moments(
    p: TailRotorParams,
    u_body: np.ndarray,
    omega_body: np.ndarray,
    cmd: dict
) -> TailRotorOutputs:
    """Tail rotor thrust/torque with uniform inflow.

    Convention:
      - Tail rotor thrust acts along +y body when ped > 0, before any tilt.
      - Rotor axis assumed ~ body +y (right). Axial flow is v component at tail hub.
    """
    ped = float(cmd.get("ped", 0.0))
    ped = float(np.clip(ped, -1.0, 1.0))

    r_t = np.array([p.arm_x, p.arm_y, p.arm_z], dtype=float)
    v_tail = u_body + np.cross(omega_body, r_t)
    u, v, w = float(v_tail[0]), float(v_tail[1]), float(v_tail[2])

    # Map pedal -> collective pitch about tail rotor axis
    theta0 = p.theta_coll_0 + ped * p.theta_coll_range

    # Tail rotor axis ~ +y, so axial component is v. In-plane is x-z.
    Vxz = np.hypot(u, w)
    mu = Vxz / (p.Omega * p.R + 1e-9)
    # Thrust is along +y, so moving along +y is a climb for this rotor
    lam_w = -v / (p.Omega * p.R + 1e-9)

    ct0 = _thrust_coeff(p, theta0, mu, 0.0)
    ct_slope = ct0 - _thrust_coeff(p, theta0, mu, 1.0)
    lam_i = solve_coupled_inflow(ct_slope, ct0, mu, lam_w)
    lam = lam_i - lam_w

    Ct = _thrust_coeff(p, theta0, mu, lam)
    Ct = float(np.clip(Ct, -p.Ct_max, p.Ct_max))
    Cq = _torque_coeff(p, Ct, mu, lam)

    q = 0.5 * p.rho * (p.Omega * p.R) ** 2
    A = np.pi * p.R * p.R
    T = q * A * Ct
    Q = q * A * p.R * Cq

    # Thrust direction (+y), with optional downward tilt giving small +z.
    Fy = T * np.cos(p.tilt_down)
    Fz = T * np.sin(p.tilt_down)
    F = np.array([0.0, Fy, Fz], dtype=float)

    # Saturate thrust magnitude (represents power/authority limits)
    Tmag = float(np.hypot(Fy, Fz))
    if Tmag > p.thrust_max:
        s = p.thrust_max / (Tmag + 1e-9)
        F *= s
        T *= s
        Q *= s

    M = np.cross(r_t, F)

    # Tail rotor torque reaction about its axis (approx +y).
    M[1] += p.k_torque * Q

    return TailRotorOutputs(
        F_b=F, M_b=M, T=float(T), Q=float(Q), inflow=float(lam_i), Ct=float(Ct), Cq=float(Cq)
    )

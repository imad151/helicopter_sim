from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..params import RotorParams
from .inflow import solve_coupled_inflow


@dataclass
class MainRotorOutputs:
    F_b: np.ndarray      # force in body [N]
    M_b: np.ndarray      # moment in body about CG [N*m]
    inflow: float        # uniform induced inflow lambda_i [-]
    Ct: float
    Cq: float
    H: float             # in-plane rotor force magnitude [N]


def _thrust_coeff(p: RotorParams, theta: float, mu: float, lam: float) -> float:
    sigma = p.Nb * p.c / (np.pi * p.R)
    # Low-order approximation: linear lift with induced inflow term.
    Ct = (sigma * p.a / 2.0) * (theta * (1.0 / 3.0 + 0.5 * mu * mu) - 0.5 * lam)
    return Ct


def _torque_coeff(p: RotorParams, Ct: float, mu: float, lam: float) -> float:
    sigma = p.Nb * p.c / (np.pi * p.R)
    # Profile + induced. Keep it simple, but energetically consistent.
    Cq_profile = (sigma * p.cd0 / 8.0) * (1.0 + 4.65 * mu * mu)
    Cq_induced = p.e_induced * lam * Ct
    return Cq_profile + Cq_induced


def _h_force_coeff(p: RotorParams, Ct: float, mu: float, lam: float) -> float:
    sigma = p.Nb * p.c / (np.pi * p.R)
    lam_eff = np.sign(lam) * max(abs(lam), p.lambda_min)
    # Classic split: profile drag ~ mu, induced component grows with Ct and mu.
    Ch_profile = (sigma * p.cd0 / 8.0) * mu
    Ch_induced = 0.5 * Ct * mu / lam_eff
    return p.k_H * (Ch_profile + Ch_induced)


def main_rotor_forces_moments(
    p: RotorParams,
    u_body: np.ndarray,
    omega_body: np.ndarray,
    beta: np.ndarray,
    cmd: dict
) -> MainRotorOutputs:
    """Main rotor force/moment build-up.

    - Uses uniform inflow (momentum-consistent).
    - Uses flapping angles beta = [beta0, beta1c, beta1s] to tilt thrust.
    - Adds a simple in-plane rotor force (H-force) opposing horizontal hub velocity.
    - Adds a small cyclic-induced moment about CG (useful for control plug-in, but optional).
    """
    beta0, beta1c, beta1s = float(beta[0]), float(beta[1]), float(beta[2])

    # Hub location (body axes): x fwd, y right, z down.
    r_h = np.array([p.hub_x, p.hub_y, p.hub_height], dtype=float)
    v_hub = u_body + np.cross(omega_body, r_h)

    u, v, w = float(v_hub[0]), float(v_hub[1]), float(v_hub[2])

    # Controls
    collective = float(cmd.get("collective", 0.0))
    cyclic_lon = float(cmd.get("cyclic_lon", 0.0))
    cyclic_lat = float(cmd.get("cyclic_lat", 0.0))

    theta0 = p.theta_coll_0 + np.clip(collective, -1.0, 1.0) * p.theta_coll_range
    theta1c = np.clip(cyclic_lon, -1.0, 1.0) * p.theta_cyclic_max
    theta1s = np.clip(cyclic_lat, -1.0, 1.0) * p.theta_cyclic_max

    Vxy = np.hypot(u, v)
    mu = Vxy / (p.Omega * p.R + 1e-9)

    # Hub velocity along +z (down), normalized. Descending reduces the flow through the disc.
    lam_w = w / (p.Omega * p.R + 1e-9)

    # Uniform induced inflow, consistent with the thrust it produces
    ct0 = _thrust_coeff(p, theta0, mu, 0.0)
    ct_slope = ct0 - _thrust_coeff(p, theta0, mu, 1.0)
    lam_i = solve_coupled_inflow(ct_slope, ct0, mu, lam_w)
    lam = lam_i - lam_w

    Ct = _thrust_coeff(p, theta0, mu, lam)
    Ct = max(Ct, 0.0)
    Cq = _torque_coeff(p, Ct, mu, lam)

    q = 0.5 * p.rho * (p.Omega * p.R) ** 2
    A = np.pi * p.R * p.R

    T = q * A * Ct
    Q = q * A * p.R * Cq

    # Thrust vector in body using small-angle flapping tilt:
    # beta1c tilts thrust forward/back, beta1s tilts left/right.
    Fx_T = -T * beta1c
    Fy_T = +T * beta1s
    Fz_T = -T

    # In-plane H-force opposes hub horizontal velocity in the rotor plane
    Ch = _h_force_coeff(p, Ct, mu, lam)
    H = q * A * Ch
    if Vxy > 1e-6:
        Fx_H = -H * (u / Vxy)
        Fy_H = -H * (v / Vxy)
    else:
        Fx_H = 0.0
        Fy_H = 0.0

    F = np.array([Fx_T + Fx_H, Fy_T + Fy_H, Fz_T], dtype=float)

    # Moments: hub offset + torque reaction about +z (body).
    M = np.cross(r_h, F)
    M[2] += p.k_torque * Q

    # Small cyclic-induced body moments (helps represent control authority, still physics-ish)
    M[0] += p.k_mcyc * q * A * p.R * theta1s
    M[1] += p.k_mcyc * q * A * p.R * theta1c

    return MainRotorOutputs(F_b=F, M_b=M, inflow=float(lam_i), Ct=float(Ct), Cq=float(Cq), H=float(H))

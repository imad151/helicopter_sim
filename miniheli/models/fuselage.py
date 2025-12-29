from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..params import FuselageParams, FinParams

@dataclass
class FuselageOutputs:
    F_b: np.ndarray
    M_b: np.ndarray

def fuselage_drag(p: FuselageParams, rho: float, v_body: np.ndarray) -> FuselageOutputs:
    """Quadratic drag along each body axis using separate drag areas."""
    u, v, w = map(float, v_body)
    # D = 0.5*rho*CdA*V*|V|
    Fx = -0.5 * rho * p.CdA_x * u * abs(u)
    Fy = -0.5 * rho * p.CdA_y * v * abs(v)
    Fz = -0.5 * rho * p.CdA_z * w * abs(w)
    return FuselageOutputs(F_b=np.array([Fx, Fy, Fz], dtype=float), M_b=np.zeros(3, dtype=float))

@dataclass
class FinOutputs:
    F_b: np.ndarray
    M_b: np.ndarray

def fin_aero(p: FinParams, rho: float, v_body: np.ndarray) -> FinOutputs:
    """Simple vertical fin sideforce model.

    Produces a sideforce proportional to sideslip angle and dynamic pressure.
    For small angles: beta ≈ v / sqrt(u^2 + w^2).
    Force acts along body-y (right). Moment due to arm about CG.
    """
    u, v, w = map(float, v_body)
    V = np.sqrt(u*u + v*v + w*w)
    if V < 1e-6:
        return FinOutputs(F_b=np.zeros(3, dtype=float), M_b=np.zeros(3, dtype=float))

    Vxz = np.sqrt(u*u + w*w) + 1e-9
    beta = np.arctan2(v, Vxz)

    q = 0.5 * rho * V*V
    Cl = p.cl_alpha * beta
    # Sideforce magnitude (like lift on a vertical fin)
    Y = q * p.area * Cl
    # Drag on fin (small)
    D = q * p.area * p.cd0

    # Apply sideforce + small drag aligned opposite v direction in y
    Fy = -Y
    Fx = -D * (u / (V + 1e-9))
    Fz = -D * (w / (V + 1e-9))

    F = np.array([Fx, Fy, Fz], dtype=float)
    r = np.array([p.arm_x, 0.0, p.arm_z], dtype=float)
    M = np.cross(r, F)
    return FinOutputs(F_b=F, M_b=M)

from __future__ import annotations
import numpy as np

def skew(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz,  wy],
                     [wz,  0.0, -wx],
                     [-wy, wx, 0.0]], dtype=float)

def rot_body_to_ned(phi: float, theta: float, psi: float) -> np.ndarray:
    """Rotation matrix C_bn mapping body vectors to NED.
    Euler 3-2-1: roll(phi) about x, pitch(theta) about y, yaw(psi) about z.
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth,  sth  = np.cos(theta), np.sin(theta)
    cps,  sps  = np.cos(psi), np.sin(psi)

    # C_bn = Rz(psi) * Ry(theta) * Rx(phi)
    return np.array([
        [cth*cps, sphi*sth*cps - cphi*sps, cphi*sth*cps + sphi*sps],
        [cth*sps, sphi*sth*sps + cphi*cps, cphi*sth*sps - sphi*cps],
        [-sth,    sphi*cth,                cphi*cth]
    ], dtype=float)

def euler_kinematics(phi: float, theta: float, p: float, q: float, r: float) -> np.ndarray:
    """Euler angle rates for 3-2-1 angles given body rates (p,q,r)."""
    cth = np.cos(theta)
    sth = np.sin(theta)
    tth = np.tan(theta)
    cphi = np.cos(phi)
    sphi = np.sin(phi)

    # Avoid singularity near theta=±90 deg TODO: switch to quats
    return np.array([
        p + q*sphi*tth + r*cphi*tth,
        q*cphi - r*sphi,
        q*sphi/cth + r*cphi/cth
    ], dtype=float)


def body_to_ned(vb, euler):
    phi, theta, psi = euler
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)

    C = np.array([
        [ cth*cps, sph*sth*cps-cph*sps, cph*sth*cps+sph*sps],
        [ cth*sps, sph*sth*sps+cph*cps, cph*sth*sps-sph*cps],
        [   -sth ,        sph*cth    ,        cph*cth    ]
    ])
    return C @ vb
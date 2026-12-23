from __future__ import annotations
import numpy as np

def solve_uniform_inflow(Ct: float, mu: float, lam_w: float, *, max_iter: int = 25, tol: float = 1e-10) -> float:
    """Solve uniform induced inflow lambda for a rotor in forward flight.

    Uses a momentum-consistency equation:
        Ct = 2 * lambda_i * sqrt(mu^2 + (lambda_i - lam_w)^2)

    where:
      - Ct is thrust coefficient (positive for thrust opposite body-z in our convention)
      - mu is advance ratio V_h / (Omega R)
      - lam_w is normalized axial flow contribution from body w: w/(Omega R) (positive down)

    Returns lambda_i >= 0.

    This is an implicit non-linear equation; we solve with Newton iterations.
    """
    Ct = float(Ct)
    mu = float(mu)
    lam_w = float(lam_w)

    # Initial guess (hover-like)
    lam = max(1e-6, np.sqrt(max(Ct, 1e-8) / 2.0))

    for _ in range(max_iter):
        s = np.sqrt(mu*mu + (lam - lam_w)**2)
        f = 2.0 * lam * s - Ct
        if abs(f) < tol:
            return float(max(lam, 0.0))
        # Derivative
        # d/dlam [2 lam s] = 2 s + 2 lam * (lam - lam_w)/s
        df = 2.0 * s + 2.0 * lam * (lam - lam_w) / max(s, 1e-12)
        step = f / max(df, 1e-12)
        lam_new = lam - step
        # keep non-negative and avoid collapse
        lam = float(max(0.0, lam_new))
    return float(max(lam, 0.0))


def solve_coupled_inflow(ct_slope: float, ct0: float, mu: float, lam_w: float,
                         *, max_iter: int = 50, tol: float = 1e-10) -> float:
    """Induced inflow for which blade-element thrust and momentum thrust agree.

    Blade element:  Ct = ct0 - ct_slope * (lambda_i - lam_w)
    Momentum:       Ct = 2 * lambda_i * sqrt(mu^2 + (lambda_i - lam_w)^2)

    lam_w is the normalized hub velocity against the thrust direction, so it is
    subtracted from the flow through the disc. lambda_i takes the sign of the thrust.
    """
    def f(lam):
        s = np.sqrt(mu * mu + (lam - lam_w) ** 2)
        return 2.0 * lam * s - ct0 + ct_slope * (lam - lam_w)

    # Bisection: slower than Newton, but it cannot diverge in descent
    lo, hi = -0.5, 0.5
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)

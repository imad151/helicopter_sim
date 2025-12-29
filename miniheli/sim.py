from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .params import HelicopterParams
from .dynamics import plant_rhs, default_state_hover, state_vector_view, ModelLog


@dataclass
class SimResult:
    t: np.ndarray
    X: np.ndarray
    logs: list[ModelLog]


def simulate(
    p: HelicopterParams,
    tf: float = 10.0,
    dt: float = 0.002,
    x0: np.ndarray | None = None,
    controller=None,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> SimResult:
    if x0 is None:
        x0 = default_state_hover(p)

    t0 = 0.0
    t_eval = np.arange(t0, tf + 1e-12, dt)
    logs: list[ModelLog] = []

    def rhs(t, x):
        if controller is None:
            cmd = {}
        else:
            cmd = controller(float(t), state_vector_view(x), p)
            if not isinstance(cmd, dict):
                raise TypeError("controller must return a dict like {'collective':..., 'cyclic_lon':..., 'cyclic_lat':..., 'ped':...}")
        xdot, log = plant_rhs(p, float(t), x, cmd)
        logs.append(log)
        return xdot

    sol = solve_ivp(rhs, (t0, tf), np.asarray(x0, dtype=float), t_eval=t_eval, method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    return SimResult(t=sol.t, X=sol.y.T, logs=logs)

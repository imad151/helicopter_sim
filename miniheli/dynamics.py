from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .params import HelicopterParams
from .math3d import rot_body_to_ned, euler_kinematics
from .models.main_rotor import main_rotor_forces_moments, MainRotorOutputs
from .models.tail_rotor import tail_rotor_forces_moments, TailRotorOutputs
from .models.fuselage import fuselage_drag, fin_aero, FuselageOutputs, FinOutputs
from .models.flapping import flapping_state_derivative


@dataclass
class ModelLog:
    main: MainRotorOutputs
    tail: TailRotorOutputs
    fuselage: FuselageOutputs
    fin: FinOutputs


def unpack_state(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.shape[0] != 18:
        raise ValueError(f"Expected 18-state vector, got {x.shape[0]}")
    return dict(
        pos_ned=x[0:3],
        vel_b=x[3:6],
        euler=x[6:9],
        omega_b=x[9:12],
        beta=x[12:15],
        beta_dot=x[15:18],
    )


def state_vector_view(x: np.ndarray) -> dict:
    s = unpack_state(x)
    return dict(
        x_n=float(s["pos_ned"][0]), y_e=float(s["pos_ned"][1]), z_d=float(s["pos_ned"][2]),
        u=float(s["vel_b"][0]), v=float(s["vel_b"][1]), w=float(s["vel_b"][2]),
        phi=float(s["euler"][0]), theta=float(s["euler"][1]), psi=float(s["euler"][2]),
        p=float(s["omega_b"][0]), q=float(s["omega_b"][1]), r=float(s["omega_b"][2]),
        beta0=float(s["beta"][0]), beta1c=float(s["beta"][1]), beta1s=float(s["beta"][2]),
        beta0_dot=float(s["beta_dot"][0]), beta1c_dot=float(s["beta_dot"][1]), beta1s_dot=float(s["beta_dot"][2]),
    )


def default_state_hover(p: HelicopterParams) -> np.ndarray:
    x = np.zeros(18, dtype=float)
    x[2] = -1.0
    return x


def rhs(t: float, x: np.ndarray, p: HelicopterParams, cmd: dict) -> tuple[np.ndarray, ModelLog]:
    s = unpack_state(x)
    pos_n = s["pos_ned"]
    v_b = s["vel_b"]
    eul = s["euler"]
    w_b = s["omega_b"]
    beta = s["beta"]
    beta_dot = s["beta_dot"]

    phi, theta, psi = map(float, eul)
    C_bn = rot_body_to_ned(phi, theta, psi)
    C_nb = C_bn.T

    g_n = np.array([0.0, 0.0, p.g], dtype=float)
    Fg_b = p.m * (C_nb @ g_n)

    main_out = main_rotor_forces_moments(p.main, v_b, w_b, beta, cmd)
    tail_out = tail_rotor_forces_moments(p.tail, v_b, w_b, cmd)
    fus_out = fuselage_drag(p.fuselage, p.main.rho, v_b)
    fin_out = fin_aero(p.fin, p.main.rho, v_b)

    F_b = Fg_b + main_out.F_b + tail_out.F_b + fus_out.F_b + fin_out.F_b
    M_b = main_out.M_b + tail_out.M_b + fus_out.M_b + fin_out.M_b

    # Translational dynamics in body frame
    vdot_b = (F_b / p.m) - np.cross(w_b, v_b)

    # Rotational dynamics
    I = p.I
    wdot_b = np.linalg.solve(I, (M_b - np.cross(w_b, I @ w_b)))

    # Kinematics
    posdot_n = C_bn @ v_b
    p_w, q, r = w_b
    euldot = euler_kinematics(phi, theta, p_w, q, r)

    # Flapping (true second-order)
    beta_dot_out, beta_ddot = flapping_state_derivative(p.main, beta, beta_dot, cmd, w_b)

    xdot = np.zeros(18, dtype=float)
    xdot[0:3] = posdot_n
    xdot[3:6] = vdot_b
    xdot[6:9] = euldot
    xdot[9:12] = wdot_b
    xdot[12:15] = beta_dot_out
    xdot[15:18] = beta_ddot

    log = ModelLog(main=main_out, tail=tail_out, fuselage=fus_out, fin=fin_out)
    return xdot, log


def plant_rhs(p: HelicopterParams, t: float, x: np.ndarray, cmd: dict) -> tuple[np.ndarray, ModelLog]:
    return rhs(t, x, p, cmd)

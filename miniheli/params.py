from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RotorParams:
    rho: float                  # air density [kg/m^3]
    R: float                    # rotor radius [m]
    c: float                    # mean blade chord [m]
    Nb: int                     # number of blades
    Omega: float                # rotor speed [rad/s]
    a: float                    # lift curve slope [1/rad]
    cd0: float                  # profile drag coefficient (section)
    e_induced: float            # induced power factor (>=1)
    theta_coll_0: float         # collective pitch bias [rad]
    theta_cyclic_max: float     # cyclic command -> pitch amplitude [rad]
    theta_coll_range: float     # collective command -> pitch range [rad]
    gamma: float                # Lock number [-]
    beta_wn: float              # flapping natural frequency [rad/s]
    beta_zeta: float            # flapping damping ratio [-]
    hub_height: float           # hub position z (down) relative to CG [m]
    hub_x: float                # hub position x relative to CG [m]
    hub_y: float                # hub position y relative to CG [m]
    k_torque: float             # torque reaction scale about +z body
    k_H: float                  # scales in-plane rotor force (H-force)
    k_mcyc: float               # scales cyclic-induced body moments
    lambda_min: float           # floor for induced calculations


@dataclass(frozen=True)
class TailRotorParams:
    rho: float
    R: float
    c: float
    Nb: int
    Omega: float
    a: float
    cd0: float
    e_induced: float
    theta_coll_0: float
    theta_coll_range: float
    Ct_max: float               # coefficient clamp
    arm_x: float                # position relative CG [m]
    arm_y: float
    arm_z: float
    thrust_max: float           # max tail thrust magnitude [N]
    tilt_down: float            # tilt about body-y (downwash) [rad]
    k_torque: float             # torque reaction scale about +y body


@dataclass(frozen=True)
class FuselageParams:
    CdA_x: float
    CdA_y: float
    CdA_z: float


@dataclass(frozen=True)
class FinParams:
    area: float
    arm_x: float
    arm_z: float
    cl_alpha: float
    cd0: float


@dataclass(frozen=True)
class HelicopterParams:
    m: float
    I: np.ndarray
    g: float
    main: RotorParams
    tail: TailRotorParams
    fuselage: FuselageParams
    fin: FinParams


def default_heli_params() -> HelicopterParams:
    m = 3.2
    I = np.diag([0.070, 0.080, 0.130])
    g = 9.81

    main = RotorParams(
        rho=1.225,
        R=0.62,
        c=0.05,
        Nb=2,
        Omega=210.0,
        a=5.7,
        cd0=0.012,
        e_induced=1.15,
        theta_coll_0=np.deg2rad(7.0),
        theta_cyclic_max=np.deg2rad(8.0),
        theta_coll_range=np.deg2rad(8.0),
        gamma=8.0,
        beta_wn=210.0,
        beta_zeta=0.75,
        hub_height=0.12,
        hub_x=0.0,
        hub_y=0.0,
        k_torque=1.0,
        k_H=1.0,
        k_mcyc=0.12,
        lambda_min=0.02
    )

    tail = TailRotorParams(
        rho=1.225,
        R=0.12,
        c=0.028,
        Nb=2,
        Omega=900.0,
        a=5.7,
        cd0=0.012,
        e_induced=1.2,
        theta_coll_0=np.deg2rad(2.0),
        theta_coll_range=np.deg2rad(10.0),
        Ct_max=0.012,
        arm_x=-0.70,
        arm_y=0.0,
        arm_z=0.05,
        thrust_max=45.0,
        tilt_down=np.deg2rad(0.0),
        k_torque=1.0
    )

    fuselage = FuselageParams(
        CdA_x=0.040,
        CdA_y=0.060,
        CdA_z=0.020
    )

    fin = FinParams(
        area=0.015,
        arm_x=-0.75,
        arm_z=0.03,
        cl_alpha=2.8,
        cd0=0.02
    )

    return HelicopterParams(m=m, I=I, g=g, main=main, tail=tail, fuselage=fuselage, fin=fin)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

from miniheli import simulate
from miniheli import HelicopterParams, default_heli_params, SimResult
from miniheli import body_to_ned
from miniheli.dynamics import plant_rhs

import time

def find_hover_trim(p: HelicopterParams):
    """Solve for the controls and tilt that hold the helicopter still in hover."""
    def residual(z):
        x, cmd = _hover_state(p, z)
        xdot, _ = plant_rhs(p, 0.0, x, cmd)
        return np.concatenate([xdot[3:6], xdot[9:12]])

    sol = root(residual, np.zeros(6))
    if not sol.success:
        raise RuntimeError(f"No hover trim found: {sol.message}")
    return sol.x


def _hover_state(p, z):
    collective, lon, lat, ped, phi, theta = z
    x = np.zeros(18)
    x[6:8] = phi, theta
    # steady flapping for constant cyclic (see models/flapping.py)
    x[13:15] = 0.6 * p.main.theta_cyclic_max * np.array([lon, lat])
    return x, {"collective": collective, "cyclic_lon": lon, "cyclic_lat": lat, "ped": ped}


class BasicPositionController:
    """Position loop -> tilt command -> attitude loop with rate damping -> cyclic.

    Cyclic acts as a moment, so it sets angular acceleration and not tilt. The attitude
    loop is what keeps the helicopter upright.
    """

    def __init__(self, target_pos_ned, p: HelicopterParams):
        self.target = np.array(target_pos_ned, dtype=float)
        self.g = p.g

        self.kp_pos = 0.6
        self.kd_pos = 1.2

        # Attitude loop, natural frequency [rad/s] and damping ratio
        self.wn_att = 8.0
        self.wn_yaw = 3.0
        self.zeta = 0.9

        trim = find_hover_trim(p)
        self.coll0, self.lon0, self.lat0, self.ped0, self.phi0, self.theta0 = trim

        # How strongly each control accelerates the body around hover
        def accel(k, h=1e-4):
            hi, lo = trim.copy(), trim.copy()
            hi[k] += h
            lo[k] -= h
            f = lambda z: plant_rhs(p, 0.0, *_hover_state(p, z))[0]
            return (f(hi) - f(lo)) / (2 * h)

        self.b_coll = accel(0)[5]    # vertical acceleration per unit collective (down)
        self.b_lon = accel(1)[10]    # pitch acceleration per unit longitudinal cyclic
        self.b_lat = accel(2)[9]     # roll acceleration per unit lateral cyclic
        self.b_ped = accel(3)[11]    # yaw acceleration per unit pedal

    def __call__(self, t, x, p):
        pos = np.array([x['x_n'], x['y_e'], x['z_d']])
        vel_b = np.array([x['u'], x['v'], x['w']])
        phi, theta, psi = x['phi'], x['theta'], x['psi']

        vel_ned = body_to_ned(vel_b, (phi, theta, psi))
        acc_cmd = self.kp_pos * (self.target - pos) - self.kd_pos * vel_ned
        ax, ay, az = np.clip(acc_cmd, -3.0, 3.0)

        # Horizontal acceleration in the heading frame -> tilt
        ax_h = np.cos(psi) * ax + np.sin(psi) * ay
        ay_h = -np.sin(psi) * ax + np.cos(psi) * ay
        phi_cmd = self.phi0 + np.clip(ay_h / self.g, -0.35, 0.35)
        theta_cmd = self.theta0 + np.clip(-ax_h / self.g, -0.35, 0.35)

        # Attitude -> angular acceleration -> controls
        wn, d = self.wn_att, 2 * self.zeta * self.wn_att
        p_dot = wn**2 * (phi_cmd - phi) - d * x['p']
        q_dot = wn**2 * (theta_cmd - theta) - d * x['q']
        r_dot = -self.wn_yaw**2 * psi - 2 * self.zeta * self.wn_yaw * x['r']

        return {
            "collective": np.clip(self.coll0 + az / self.b_coll, -1.0, 1.0),
            "cyclic_lon": self.lon0 + q_dot / self.b_lon,
            "cyclic_lat": self.lat0 + p_dot / self.b_lat,
            "ped": np.clip(self.ped0 + r_dot / self.b_ped, -1.0, 1.0),
        }


def main():
    p = default_heli_params()

    controller = BasicPositionController(
        target_pos_ned=[0.0, 0.0, -5.0],
        p=p,
    )

    start_time = time.perf_counter()
    result = simulate(
        p=p,
        tf=15.0,
        dt=0.002,
        controller=controller,
    )
    print(f"Time taken for simulation: {time.perf_counter() - start_time}")

    plot_results(result)


def plot_results(res: SimResult):
    t = res.t
    x = np.array(res.X)

    pos = x[:, 0:3]
    vel = x[:, 3:6]
    eul = x[:, 6:9]
    beta = x[:, 12:15]

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(t, pos[:, 0], label="North")
    plt.plot(t, pos[:, 1], label="East")
    plt.plot(t, -pos[:, 2], label="Altitude")
    plt.ylabel("Position [m]")
    plt.legend()
    plt.grid()

    plt.subplot(3, 1, 2)
    plt.plot(t, vel[:, 0], label="u")
    plt.plot(t, vel[:, 1], label="v")
    plt.plot(t, vel[:, 2], label="w")
    plt.ylabel("Body Velocity [m/s]")
    plt.legend()
    plt.grid()

    plt.subplot(3, 1, 3)
    plt.plot(t, eul[:, 0], label="Roll")
    plt.plot(t, eul[:, 1], label="Pitch")
    plt.plot(t, eul[:, 2], label="Yaw")
    plt.ylabel("Euler Angles [rad]")
    plt.xlabel("Time [s]")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(t, beta[:, 0], label="beta0")
    plt.plot(t, beta[:, 1], label="beta1c")
    plt.plot(t, beta[:, 2], label="beta1s")
    plt.xlabel("Time [s]")
    plt.ylabel("Flapping [rad]")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()

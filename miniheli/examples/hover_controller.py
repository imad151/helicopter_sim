import numpy as np
import matplotlib.pyplot as plt

from miniheli import simulate
from miniheli import HelicopterParams, default_heli_params, SimResult
from miniheli import body_to_ned

import time

class BasicPositionController:
    def __init__(self, target_pos_ned):
        self.target = np.array(target_pos_ned, dtype=float)

        self.kp_pos = 0.6
        self.kd_pos = 0.9
        self.kp_yaw = 1.0

        self.g = 9.81
        self.mass = None

    def __call__(self, t, x, p):
        pos = np.array([x['x_n'], x['y_e'], x['z_d']])
        vel_b = np.array([x['u'], x['v'], x['w']])
        euler = np.array([x['phi'], x['theta'], x['psi']])

        phi, theta, psi = euler

        vel_ned = body_to_ned(vel_b, euler)

        pos_err = self.target - pos
        acc_cmd = self.kp_pos * pos_err - self.kd_pos * vel_ned
        acc_cmd = np.clip(acc_cmd, -3.0, 3.0)

        ax, ay, az = acc_cmd

        phi_cmd   =  ay / self.g
        theta_cmd = -ax / self.g

        phi_cmd   = np.clip(phi_cmd,   -0.35, 0.35)
        theta_cmd = np.clip(theta_cmd, -0.35, 0.35)

        yaw_rate_cmd = self.kp_yaw * (-psi)

        collective = 0.5 - az / (2 * self.g)
        collective = np.clip(collective, 0.25, 0.75)

        return {
            "collective": collective,
            "cyclic_lon": theta_cmd,
            "cyclic_lat": phi_cmd,
            "ped": yaw_rate_cmd,
        }


def main():
    p = default_heli_params()

    controller = BasicPositionController(
        target_pos_ned=[0.0, 0.0, -5.0],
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

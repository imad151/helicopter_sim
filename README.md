# miniheli_sim (Python)

Nonlinear 6-DoF rigid-body + rotorcraft force/moment build-up for a **generic RC-scale helicopter**.
- 18-state plant (position, body velocity, attitude, body rates, main-rotor flapping angles and rates)
- 4 control inputs (collective, longitudinal cyclic, lateral cyclic, pedal)
- Bring your own controller, or start from the hover example. You provide `u = controller(t, state, params)`.

## Install
```bash
git clone https://github.com/imad151/helicopter_sim
cd helicopter_sim
pip install -e .
```

## Quick run
```bash
pip install matplotlib
python -m miniheli.examples.hover_controller
```
Climbs from 1 m to 5 m, holds position, and plots the result.

## Use as a plant for controller design

```python
from miniheli import default_heli_params, simulate

p = default_heli_params()

def my_controller(t, s, p):
    # s is a dict view of the current state
    return {"collective": 0.5, "cyclic_lon": 0.0, "cyclic_lat": 0.0, "ped": 0.0}

result = simulate(p, tf=2.0, dt=0.002, controller=my_controller)
# result.t is (N,), result.X is an (N, 18) state array.
# result.logs holds forces and moments for every solver evaluation, so it is longer than N.
```

## State ordering (18)
0..2: position NED [m] (x_n, y_e, z_d)  
3..5: body velocity [m/s] (u, v, w)  
6..8: Euler angles [rad] (phi, theta, psi)  
9..11: body rates [rad/s] (p, q, r)  
12..14: main-rotor flapping [rad] (beta0, beta1c, beta1s)  
15..17: main-rotor flapping rates [rad/s]

Notes:
- Body axes: x forward, y right, z down (standard aerospace NED body).
- Euler: 3-2-1 roll-pitch-yaw (phi, theta, psi).

## Modeling notes
This is a **nonlinear** plant with:
- Newton–Euler rigid body dynamics
- Main-rotor thrust/torque via blade-element + momentum consistency (implicit inflow solve each step)
- Main-rotor flapping second-order dynamics (Lock-number based), coupled to cyclic and body rates
- Tail rotor thrust + torque
- Fuselage quadratic drag
- Fin sideforce (simple lift model)

You can refine/replace submodels by editing `miniheli/models/*.py`.

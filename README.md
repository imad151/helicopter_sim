# miniheli_sim (Python)

Nonlinear 6-DoF rigid-body + rotorcraft force/moment build-up for a **generic RC-scale helicopter**.
- 18-state plant (position, body velocity, attitude, body rates, main-rotor flapping angles and rates)
- 4 control inputs (collective, longitudinal cyclic, lateral cyclic, pedal)
- No controller included; you provide `u = controller(t, state)`.

## Install
```bash
pip install numpy scipy
```

## Quick run
```bash
python -m miniheli.examples.run_open_loop
```

## Use as a plant for controller design

```python
from miniheli import make_default_params, simulate

p = make_default_params()

def my_controller(t, s):
    # s is a dict view of the current state
    return dict(coll=0.55, lon=0.0, lat=0.0, ped=0.0)

t, X, logs = simulate(p, t_span=(0, 10), x0=None, controller=my_controller)
# X is (N, 18) state array, logs includes forces/moments and solved inflow.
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

# Supplied motor model + PhysX + NMPC

This new backend implements the requested combination:

```text
Reference + actual state
 → NMPC (simplified nonlinear prediction)
 → thrust/body-rate commands
 → nominal rate loop and allocation
 → supplied motor response and force/moment law
 → PhysX rigid-body integration
 → actual state, feedback and Gaussian camera pose
```

Select `configs/isaac_motor_nmpc.json`. Its nominal mass is **0.87 kg**, confirmed
by the user on November 16. Inertia, arms, rotor coefficients/inertia, motor time
constant and quadratic drag use the supplied repository's values. Their source
is recorded in `parameter_provenance`; they are not relabeled as measurements.
The old Campaign 1/2 files and their frozen configurations are unchanged.

## Which code owns each part

| Part | File |
| --- | --- |
| NMPC prediction and direct thrust/body-rate output | `control/quadrotor_mpc.py` |
| Motor response, allocation and applied load equations | `isaac_sim/repo_motor_forces.py` |
| PhysX coupling and actual-state readback | `isaac_sim/native_motor_backend.py` |
| Existing rigid-body USD authoring and authored mass/inertia checks | `isaac_sim/native_backend.py` |
| Native runner, tests, streaming and collection | `isaac_sim/native_rollout.py` |

The motor force module does not call the source RK4 body integrator. PhysX is
solely responsible for position, velocity, rotation and body angular velocity.
Four rotor speeds remain explicit motor states. The source's first-order motor
ODE is integrated analytically under held desired speeds. Mean rotor speeds,
squared speeds and speed derivatives provide interval-average external loads.
Body orientation/velocity are sampled at the physics-step start, so the coupling
has finite-step error; this is not a bitwise replica of the source RK4 solver.

## No duplicate dynamics

PhysX gravity is enabled; external applied force excludes gravity. Native body
gyroscopic forces are enabled; the applied external torque excludes the rigid
body `-Omega × (J Omega)` term already handled by PhysX. It DOES include:

- Aerodynamic rotor thrust and allocation moments.
- Quadratic translational drag relative to wind and quadratic rotational drag.
- Rotor acceleration reaction `-J_motor * (d @ motor_dot) * e3`.
- Rotor gyroscopic torque `-Omega × (J_motor * (d @ motor_speed) * e3)`.
- Configured external force / acceleration disturbance.

Motor saturation is recorded explicitly. No extra legacy first-order thrust or
rate lag is applied to the actual plant; the inherited legacy `step()` is never
called. `rate_time_constant_s`, `thrust_time_constant_s` and `linear_drag_per_s`
in this profile are NMPC PREDICTION approximations only. The actual motor/drag
parameters have their own explicit keys.

Mass and diagonal inertia are authored on the PhysX body and checked after reset.
Forces/torques are transformed into world coordinates for the native API. The
visual/collision body remains a proxy cuboid; this does not reproduce the drone's
physical collision shape or provide reconstructed-room collision geometry.

## Run the native validation first

On the remote laptop, from the root of a checkout containing this change, using
Isaac's bundled Python (deactivate Conda):

```bash
bash Workflow/Simulation/isaac_sim/run_native.sh \
  --config Workflow/Simulation/configs/isaac_motor_nmpc.json \
  --checks --duration 3
```

This performs hover, rate-axis, yaw, actual inertia/mass and floor checks. For the
new motor backend it additionally compares one second of identical thrust/rate
commands with the supplied source motor/RK4 implementation. That check uses
explicit finite-discretization tolerances, not hardware measurements.
Expected report backend: **`isaac_physx_repo_motor`**. A legacy backend label means
the old profile was selected. No RGB is requested by this initial test.

For a full nominal figure eight after successful checks, omit `--duration 3`.
For the streamed viewer, add `--stream` and use the existing WebRTC workflow.
For Gaussian observations, start the pose-render service in the 3DGUT environment
and pass `--render-url http://127.0.0.1:8766` to the native runner. Run a nominal
pilot before enabling `--randomize` or collecting a large dataset. Randomization
samples motor parameters around the corrected nominal mass when explicitly enabled.

The default native runner profile is still the legacy profile. The explicit new
`--config` argument is required. The custom `run.sh` rejects this PhysX profile;
it must be run through `isaac_sim/run_native.sh`.

## Validation status

Local CPU tests pass for all seven independent source derivative fixtures,
including wind, drag and rotor-momentum terms after removing the two PhysX-owned
terms. Additional tests cover confirmed-mass hover, analytic motor/load averaging
against numerical quadrature, invalid inputs, parameter randomization and a
mocked native API wiring test. The latter checks API calls, not PhysX dynamics.

Full native runtime validation requires the remote Isaac installation. Until
that run completes and its report passes, this backend is **implemented but not
validated in native PhysX**. It must not be represented as an already validated
hardware model, nor retroactively assigned to Campaign 1.

# Local policy pipeline review — November 27, 2026

GitHub and the local base were both at `ae72a85` before this review. Previously
uncommitted local learning, comparison tools and native motor adapter are included
with the reviewed changes. Generated datasets, videos and weights remain ignored.

## Architecture

Analytical NMPC prediction produces thrust (N) and body XYZ rates (rad/s). The
local actual plant is the supplied repository's motor model and RK4 body dynamics,
with confirmed nominal mass 0.87 kg. Actual pose determines Gaussian camera RGB.
The student receives RGB/position histories and a reference horizon; simulator
velocity, attitude and motor states remain privileged diagnostics.

Isaac remains a separate backend. The new adapter applies repository motor loads
and leaves body integration to PhysX. Its local source-equation and mocked API
checks pass, but **native Isaac runtime validation has not been run**. It is not
the backend used by the local policy experiments or historical Campaign 1.

## Review fixes

- Validate the actual frozen configuration hash during evaluation, seed uniqueness
  within/across splits, and the policy's 20 Hz/21-reference-state contract.
- Require each collected episode configuration to match its frozen version.
- Check the terminal state after the final student physics interval, so the last
  command cannot produce an unreported failure that is counted as success.
- Atomically replace checkpoints; interrupted writes preserve the prior file.
- Weight training loss by samples, including the smaller final minibatch.
- Add a dataset-version preparation command that refuses overwrites.
- Allow result plots to show more than two episodes, validation episodes and
  episodes with no accepted student frames.

## Checks executed locally

- Simulation CPU discovery suite: 39 tests passed.
- Native force/coupling mock, bridge, UI compatibility and learning tests:
  14 tests passed. Native mocks do not validate PhysX runtime behavior.
- Latest dataset full integrity audit: 5,399 train, 1,303 validation and 1,345 test
  samples; RGB checksums, labels, timestamps and episode configurations passed.
- Existing checkpoint: 1,345 causal histories and six paired offline/runtime
  prediction comparisons passed.
- Real-data CPU forward/backward pass, optimizer step and checkpoint save/load
  round trip passed. This is a wiring check, not a new trained policy.
- Python compilation, learning shell syntax, result plot generation and Git
  whitespace checks passed.

No remote session, new GPU training run or native Isaac test was performed.
The old dataset versions and checkpoints were preserved.

## Training decision

Two local behavior-cloning experiments already ran. Both completed 0/2 held-out
flights. Latest training used 8/2/2 episodes and 8,047 image/action pairs; the
student stopped at 4.20 s and 1.90 s under the 30 cm tracking guard. Lower offline
loss did not establish a working controller. Failure causes are not isolated.

Next: bounded expert recovery-state collection in a new development version,
followed by student-only closed-loop validation. Diagnose observation limitations
alongside distribution shift. Keep new final test seeds untouched during tuning.
If needed, implement DAgger to label student-visited states; that collector is not
implemented yet. Scale collection only after these checks, and validate the
PhysX motor adapter before transferring collection to Isaac.

See `Workflow/Learning/README.md` for commands and retained results, and
`Workflow/Simulation/isaac_sim/REPO_MOTOR_PHYSX.md` for native validation steps.

# Training loss, state errors and intervention audit — December 1, 2026

This review reads the four saved v3 training/evaluation runs. No new neural
training, student flight, human intervention or final test prediction was run.
The larger v4 campaign is not the source of these graphs.

## Human-in-the-loop status

There is no implemented human steering, takeover, corrective labeling or approval
hook inside collection, optimization or student validation. Offline viewing of
pilot images/plots is review, not an intervention algorithm.

Collection uses NMPC expert labels. It requires finite synchronized observations,
solved expert actions, command bounds and image checksums; expert tracking gates
are 25 cm throughout and 5 cm after 5 s. Failed episodes do not enter the training
index. Failed student commands are never substituted for expert labels. Student
validation has no teacher fallback; it stops on 30 cm error / 1.5 m/s speed.
These checks reduce bad-data risk but do not certify expert optimality or hardware
accuracy. A difficult state is not a corrupt label if the expert correction is
valid. Human review/takeover would be a new feature, with explicit intervention
and action-source records; none is claimed here.

## Loss interpretation

| Run | Train loss: first → last | Best validation loss | Selected epoch |
| --- | --- | --- | --- |
| Visual, ordinary | 0.968 → 0.246 | 0.681 | 12/20 |
| Visual, recovery-balanced | 21.768 → 0.449 | 11.007 | 6/14 |
| Full state + RGB, ordinary | 0.953 → 0.061 | 0.375 | 24/32 |
| Full state + RGB, recovery-balanced | 20.735 → 0.00168 | 5.109 | 55/60 |

These are standardized expert-command MSEs, not metres. Ordinary panels use all
frames; balanced panels use equally weighted recovery/ordinary group losses.
Compare train/validation within each panel; do not rank different objective
weightings by their raw loss magnitudes. Training loss decreases without a
numerical explosion. Validation plateaus or worsens, leaving a generalization
gap. The ordinary full-state validation worsens after its selected checkpoint.
The large balanced train/validation gap is evidence consistent with overfitting,
not evidence that fitting more epochs produces reliable control. Evaluated
flights use selected best checkpoints, not the final epoch's weights.

## Physical state errors

Errors are actual minus reference position/velocity in the same Vicon/world
frame. Yaw error wraps to [-180, 180] degrees. Position magnitudes and RMS are
computed before aggregation, so opposite signed errors do not cancel. Each
flight is shown separately. Failed-prefix RMS is not ranked against full-flight
RMS. No roll/pitch, motor-speed or achieved-thrust tracking reference is invented.

For the only model completing all flights (full-state + recovery-balanced):

| Seed | Full-flight position RMS | Maximum position error after 5 s | Within 5 cm after 5 s? |
| --- | --- | --- | --- |
| 510000 | 2.11 cm | 1.82 cm | Yes |
| 510001 | 9.43 cm | 18.88 cm | No |
| 510002 | 1.62 cm | 2.16 cm | Yes |
| 510003 | 2.34 cm | 2.66 cm | Yes |

The 5 cm post-recovery check is an additional diagnostic over recorded 20 Hz
samples, not a replacement for the original completion rule. Thus the original
4/4 completion under the 30 cm guard remains correct, while 3/4 meet this stricter
precision criterion. Initial position errors of approximately 9.7–14.3 cm were
deliberately randomized and are not a newly discovered frame offset.

Seed 510001 has mean XYZ error after 5 s of [+5.37, -3.19, +5.57] cm. The error
oscillates and returns closer to the reference toward the end; it is not one
constant translation. Other flights have different biases. In this same seed,
the expert's post-5-second RMS/max errors are 0.804/0.829 cm, versus the student's
9.937/18.879 cm. Both share the starting state, reference and simulated plant.

This establishes a learned closed-loop tracking deficiency for that condition.
It does not uniquely identify the network architecture, available observations,
coverage, optimization, clipping or normalization as the root cause. The recorded
state is simulated ground truth; these are flight-tracking errors, not the earlier
3DGS depth-fidelity offset or direct real-Vicon measurements. Candidate camera
alignment still affects rendered inputs and is not independently validated here.

## Artifacts and reproduction

Run `Workflow/Learning/audit_training_results.py --version VERSION --output NEW_FOLDER`.
The saved audit hashes every consumed JSON/JSONL and checks position-error
recomputation, matching reference times, shared initial state and evaluated
checkpoint identity. Two metric tests verify signed error, wrapped yaw units and
RMS without cancellation.

Output under
`data/scene_20261025_200034/learning/analytical_nmpc_v3_recovery_20261128/review/training_state_audit_20261201/`:

- `loss_curves.{png,pdf,svg}` — four actual train/validation histories.
- `closed_loop_errors.{png,pdf,svg}` — each seed, all student methods and NMPC.
- `state_components.{png,pdf,svg}` — XYZ position/velocity and yaw errors, low/high-error examples.
- `position_bias.{png,pdf,svg}` — per-flight signed offsets after recovery.
- `loss_metrics.csv`, `state_metrics.csv`, `audit.json` — exact values and source hashes.

Next, require precision/recovery reporting alongside completion; diagnose the
problematic seed and the real-sensor observation contract before treating the
policy as ready. Human-in-the-loop should not be claimed until an explicit
intervention/review workflow is implemented and recorded.

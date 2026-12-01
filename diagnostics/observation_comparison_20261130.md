# Observation diagnostic — November 30, 2026

The recovery-balanced full-state + RGB student completed all four development
validation flights. Both visual-only students completed zero. All flights used
the same analytical motor/RK4 plant; PhysX was not used or modified.

| Inputs | Sampling | Epochs / best | Completed |
| --- | --- | --- | --- |
| RGB, position history, reference | Ordinary | 20 / 12 | 0/4 |
| Same + true physical state | Ordinary | 32 / 24 | 0/4 |
| RGB, position history, reference | Recovery-balanced | 14 / 6 | 0/4 |
| Same + true physical state | Recovery-balanced | 60 / 55 | 4/4 |

Extra state is current velocity, rotation, body rates, four rotor speeds and
achieved aerodynamic thrust. No expert target action, future actual state or
sampled dynamics parameter is an input. The extra input weights increase the
network from 303,796 to 305,076 parameters; the CNN and hidden widths are shared.
The diagnostic retains RGB, so this is an input-addition study, not a pure
state-only student or a demonstration that vision is being used effectively.

All protocols use the same nominal mass (0.87 kg), demonstrations, reference,
train/validation seeds, input/action units, 20 Hz decisions, 200 Hz physical
integration, training seed 777, 60-epoch cap and early-stopping rule. Corresponding
ordinary/balanced runs share their sampling and checkpoint-selection protocol.
Different actual epoch counts and the small parameter difference limit causal
attribution. Four previously used validation seeds and one initialization per
protocol do not establish generalization or statistical significance.

The ordinary full-state model survived 6.05–16.15 seconds, versus 1.25–2.15 for
ordinary visual. The balanced full-state model completed 34.35, 36.75, 34.95 and
37.70 seconds. Full-flight RMS errors were 2.11, 9.43, 1.62 and 2.34 cm; pooled
RMS was 5.09 cm including initial recovery. One flight still has substantial
tracking error. Completion means passing the shared 30 cm / 1.5 m/s guards;
it is not a precision or sim2real certification. Failure-prefix RMS is not
compared with completed-flight RMS.

Checks passed: ten learning unit tests; exact current-state feature contract;
quaternion-sign invariance; separate diagnostic schema; backward-compatible visual
preprocessing; and 12 offline/runtime full-state prediction checks per diagnostic
checkpoint. Each of those used all 2,875 validation histories. Comparison checks
verified initial state/reference equality, action normalization, frozen data
configuration, analytical backend and zero expert calls during student rollout.
Both diagnostic checkpoint hashes match their archived training sources. Final
test samples were not used for predictions or model selection.

Code: `Workflow/Learning/{observations,data,policy,train,evaluate}.py`, explicit
`--observation-mode full_state`; visual remains the default. Comparison driver:
`Workflow/Learning/compare_observations.py`. Native Isaac code is unchanged.

Results: `data/scene_20261025_200034/learning/analytical_nmpc_v3_recovery_20261128/`:

- `review/full_state_comparison_20261130/flight_completion.png`
- `review/full_state_comparison_20261130/tracking_errors.png`
- `review/full_state_comparison_20261130/diagnosis.json`
- `evaluation/bc_full_state_balanced_001_validation/seed_*/student_rollout.mp4`

Interpretation: a learned controller can complete these flights without PhysX.
State information together with recovery-balanced training substantially helps
this setup. It remains unresolved which signals are necessary, whether a better
history encoder could infer them, and how performance changes with unseen
conditions. Next, replace simulator-only rotor/thrust signals with hardware-feasible
measurements or estimates, broaden validation, and only then use fresh final tests.

# Weekly update — November 13, 2026

Suggested title: **Building and evaluating a 3DGS drone imitation-learning pipeline**

Main message: **The simulator and expert-label collection pipeline are working.
The next step is to improve tracking under model mismatch and review the scene
before generating the large training dataset.**

Six main slides, approximately 8–10 minutes. Keep controller equations and detailed
campaign settings as backup. Distinguish the controlled controller experiment
from the two historical dataset campaigns throughout.

## Slide 1 — Goal and progress

**Slide text**

- Goal: train a visual policy to follow a reference route in the reconstructed scene.
- Built a pipeline linking MPC, full motor dynamics, actual camera pose and 3DGS RGB.
- Collected versioned pilot data; student training has not started.

**What to say**

“This week I focused on making the simulation and expert labels consistent.
The drone now moves through the full motor dynamics, and the camera follows its
actual position and attitude.”

**Visual**

Use one saved RGB frame beside the reference/actual path. The pilot contact sheet
is available at:
[Saved RGB](../data/scene_20261025_200034/isaac_sim/campaigns/campaign_v2_motor_mpc/pilot_test/runs/remote_20261112T171349Z_seeds_90000003_90000005/episode_0001/visualization/rgb_contact_sheet.png).
Avoid implying that scene geometry or physical camera mounting is fully validated.

## Slide 2 — Two expert pipelines, one simulated drone

**Slide text**

```text
A: Linear MPC → geometric conversion ─┐
                                     ├→ rate loop → motors → full dynamics
B: Nonlinear MPC → thrust/body rates ─┘
                                                       ↓
                                         actual state + rendered RGB
```

- A predicts position, velocity and yaw; B also predicts attitude/actuator response.
- Both ultimately command thrust/body rates and use the same full motor plant.
- Save RGB + current state + reference horizon paired with the expert command.

**What to say**

“The simplified prediction model and the actual simulated plant are separate.
The geometric controller converts the linear MPC output; it is not the drone
physics. In the comparison, both methods drive exactly the same full drone.”

**Clarification**

The shared plant is the supplied motor/RK4 model in the custom simulator. The
historical Isaac PhysX campaign used a different plant. Neither MPC predicts all
individual motor states. The motor model uses inherited parameters, not measured
airframe identification.

## Slide 3 — Controlled comparison: tracking versus computation

**Slide text**

Same reference, initial full state, plant, final command bounds and 20 Hz control.
Existing controller-specific cost formulations retained; neither jointly retuned.

| 3 m A-to-B task, 4 s movement | Linear MPC + geometric conversion | NMPC |
| --- | ---: | ---: |
| Position RMS error | 0.66 cm | 0.15 cm |
| Mean complete controller call | 2.1 ms | 14.3 ms |

- NMPC gave tighter tracking and less endpoint pitch oscillation in this task.
- The linear pipeline required less computation.
- Results depend on task and tuning; this is not a universal ranking.

**Visual**

Play the 8-second [A-to-B animation](../data/scene_20261025_200034/simulation/controller_comparison_20261112/a_to_b_controller_comparison.mp4).
Use the [comparison plots](../data/scene_20261025_200034/simulation/controller_comparison_20261112/a_to_b_nominal.png)
if discussing the error and timing. The A-to-B animation is a mechanical
illustration from simulated poses, not a reconstructed-room flight.

For the reconstructed scene, show a short excerpt from the
[side-by-side Gaussian video](../data/scene_20261025_200034/simulation/controller_comparison_20261112/figure8_controller_comparison.mp4).

**What to say**

“Both methods follow the route. NMPC predicts attitude response, while the linear
method handles it through geometric conversion. On this quicker move NMPC had
lower error, at a higher computational cost.”

**Measurement note**

RMS is 3D position error against the time-matched reference, including starting
and ending holds. Controller timing includes command preparation, optimization
and geometric conversion where applicable. It excludes physics and rendering.
These are sequential local CPU measurements, not hard real-time guarantees.

## Slide 4 — Does a faster controller update remove oscillation?

**Slide text**

Same full plant, task and one-second prediction horizon; time-scaled cost weights.

| Linear pipeline | 20 Hz | 50 Hz |
| --- | ---: | ---: |
| Position RMS error | 6.63 mm | 6.62 mm |
| Endpoint overshoot | 1.79 mm | 2.28 mm |
| Settling after reference arrival | 0.62 s | 0.97 s |

- Increasing update frequency alone did not remove oscillation.
- Both rates met their controller deadlines in three timing repeats.
- Keep 20 Hz as the working setting while addressing model response and tuning.

**Visual**

[Rate comparison plots](../data/scene_20261025_200034/simulation/control_rate_comparison_20261112/control_rate_comparison.png)
or [rate comparison animation](../data/scene_20261025_200034/simulation/control_rate_comparison_20261112/control_rate_comparison.mp4).
Point to the endpoint recovery panel rather than showing every curve.

**What to say**

“The faster rate was computationally feasible, but it did not solve the endpoint
behavior in this test. We should improve the model or tuning rather than assume
that a higher update rate is enough.”

**Measurement note**

20 Hz uses 20 prediction steps; 50 Hz uses 50. Both use 200 Hz plant sampling.
Settling means 3D error <=5 mm and speed <=0.02 m/s for the rest of the observed
hold. Three repeats use the same deterministic trajectory, not three independent
robustness scenarios. Timing used one BLAS thread for both; avoid comparing those
absolute times directly with Slide 3's different runtime thread setup.

## Slide 5 — Pilot dataset collection and what it revealed

**Slide text**

| | Campaign 1 | Campaign 2 |
| --- | --- | --- |
| Plant / expert | Isaac PhysX / NMPC | Full motor RK4 / linear MPC + geometric conversion |
| Episodes | 3 | 6 |
| RGB/action pairs | 2,819 | 4,786 |
| Appearance augmentation | Enabled | Disabled |
| Dataset structural checks | Passed | Passed |

- Versioned settings, source/model hashes, sampled parameters and synchronized labels.
- Campaign 2 copied to both laptops, with videos and review plots.
- Pilots exposed persistent tracking bias and floor/cable rendering artifacts.

**What to say**

“The collection pipeline works and the files pass consistency checks. These are
still development pilots. A passed audit checks data alignment and integrity;
it does not prove visual fidelity or sim-to-real performance.”

**Visual**

[Collected pilot trajectory review](../data/scene_20261025_200034/isaac_sim/campaigns/campaign_v2_motor_mpc/pilot_test/reviews/collected_pilots.png)
and one RGB contact sheet. Do not merge campaigns into one training set yet.

**Important distinction**

The campaigns changed controller, plant, mass, route sizes, heading behavior,
randomization and computing environment. They are dataset versions, not a clean
algorithm comparison. Slide 3 is the controlled comparison.

## Slide 6 — Current limits and next week's plan

**Slide text**

- Improve expert tracking under parameter mismatch; compare disturbance compensation
  and controller tuning before bulk collection.
- Review scene coverage and independently verify camera mounting/alignment.
- Freeze the chosen expert and geometry/appearance randomization in a new version.
- Expand collection with disjoint episode splits, then train and evaluate a first student.

**Evidence to mention**

With only actual mass increased by 15% on the same figure eight, position RMS was
11.41 cm for the linear pipeline and 3.95 cm for NMPC. Both retain mismatch bias.
This is one deterministic perturbation, not statistical robustness validation.

**What to say**

“The main open issue is label quality under model mismatch, together with scene
coverage. I want to resolve those before spending storage and GPU time on the
large campaign. Then I can train the first visual-policy baseline.”

**Discussion for the professor**

Confirm the acceptable tracking tolerance, intended route/speed envelope and
whether the expert choice should prioritize label accuracy or collection cost.
NMPC is a candidate teacher; this update does not claim it has already replaced
the current Campaign 2 expert.

## Backup material

**Complete paired controller results**

| Position RMS | Linear MPC + geometric conversion | NMPC |
| --- | ---: | ---: |
| Gentle nominal figure eight | 0.026 cm | 0.103 cm |
| Faster nominal A-to-B move | 0.661 cm | 0.154 cm |
| Figure eight, actual mass +15% | 11.414 cm | 3.953 cm |

The gentle route favors the linear pipeline in this tuning. Do not omit this if
claiming comparative accuracy. Both controllers succeeded in the three paired
experiments, with no detected motor-allocation saturation. Test coverage is small.

**Useful answers to likely questions**

- “Full dynamics” means the simulated motor/rigid-body equations, not the geometric
  controller and not an identified model of the real airframe.
- The linear MPC gets actual XYZ position, velocity and yaw; geometric conversion
  additionally uses actual attitude/body rates. NMPC uses the richer actual state.
- A higher control rate does not remove motor/attitude response delay.
- The student is not trained yet. The current expert does not use RGB; RGB is saved
  with expert labels for later supervised policy training.
- Passing dataset audits does not establish geometry fidelity, collision safety or
  hardware transfer. There is no reconstructed-room collision model in these tests.
- The full dynamics runs outside the optimization. Replacing a plant does not
  automatically make the MPC prediction model more complex.

**Source results**

- [Paired-controller summary](../data/scene_20261025_200034/simulation/controller_comparison_20261112/comparison_summary.json)
- [Frequency-test summary](../data/scene_20261025_200034/simulation/control_rate_comparison_20261112/summary.json)
- [Campaign 2 collection review](../data/scene_20261025_200034/isaac_sim/campaigns/campaign_v2_motor_mpc/pilot_test/reviews/collection_review.json)
- [Campaign 1 native report](../data/scene_20261025_200034/isaac_sim/campaigns/campaign_v1/pilot_test/runs/run_20261111T164921Z_23732/report.json)

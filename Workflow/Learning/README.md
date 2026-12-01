# Local analytical-dynamics policy prototype

The Isaac pipelines remain in `Workflow/Simulation/isaac_sim/`. This folder adds
an independent local path; it does not replace Isaac or use the remote laptop.

For the prepared 1,000-flight campaign, pilot review, resumable collection and
progress commands, see [COLLECT_MORE.md](COLLECT_MORE.md). The December 1 pilots
passed; the remaining campaign is prepared for you to launch.

```text
COLLECTION: NMPC → thrust/body rates → supplied full motor/RK4 plant (0.87 kg nominal)
                                      ↓ actual pose
                                 3DGUT RGB → synchronized expert labels
TRAINING:   RGB history + Vicon position history + reference horizon → student actions
EVALUATION: student actions → SAME analytical motor plant → actual pose/RGB → student
```

## Latest DAgger pilot (2026-12-01)

One visual-student aggregation round is now implemented and tested locally.
Four training-only student/expert mixture rollouts added 2,948 NMPC labels,
raising train pairs from 17,360 to 20,308. Applied commands and expert target
commands are logged separately. The retrained visual student still completed
0/4 student-only validation flights (1.15–3.80 s before the stop guard), so the
pilot is not a working visual controller. No additional rounds were launched.
See [DAGGER.md](DAGGER.md) for roles, settings, results, limitations and persistent
remote training commands. No human corrections or remote jobs were used.

## Latest diagnostic (2026-11-30)

December 1 follow-up: the code has **no human-in-the-loop corrections**. The
saved-run loss/state audit shows a train/validation generalization gap, and only
3/4 completed full-state-balanced flights meet an additional 5 cm post-5-second
precision check. The original 4/4 completion used the 30 cm stop guard and is not
changed retrospectively. See [the audit](../../diagnostics/training_state_review_20261201.md)
and `audit_training_results.py` for the actual loss/error plots and definitions.

The full-state + RGB student with recovery-balanced training completed **4/4
validation flights** on the existing analytical plant. Visual-only variants remain
at 0/4. Ordinary full-state training extended flights to 6–16 s but still completed
0/4. This demonstrates that completing these local flights does not require
switching the engine to Isaac PhysX. It does not isolate a single missing input
or establish a deployable visual policy.

| Inputs | Ordinary sampling | Recovery-balanced sampling |
| --- | --- | --- |
| RGB + position history + reference | 0/4 completed | 0/4 completed |
| Same + true physical state (diagnostic) | 0/4 completed | 4/4 completed |

The diagnostic appends velocity (3), body-to-world rotation (9), body rates (3),
rotor speeds normalized by nominal hover speed (4), and achieved thrust normalized
by nominal weight (1). It keeps the 57 original features and adds 20: total 77.
It uses the same CNN and hidden widths, adding 1,280 input weights (305,076 versus
303,796 parameters). No sampled dynamics parameters, expert actions, solver plan
or future achieved states are policy inputs. Rotor/thrust signals are privileged;
this is not a hardware sensor specification.

The ordinary diagnostic trained 32 epochs (best 24); balanced trained 60 (best 55).
Both use seed 777, the same 17,360/2,875 train/validation pairs, 60-epoch cap,
20 Hz control, 200 Hz motor/RK4 physics and the corresponding visual baseline's
sampling/loss/checkpoint-selection protocol. Early stopping resulted in different
actual epoch counts. Comparison checks verify identical initial p/v/quaternion/
reference, normalization, dataset configuration and physics; no expert fallback.
There is one training initialization and four reused development validation seeds.
This is a diagnostic comparison, not a final generalization benchmark.

Completed diagnostic flights had RMS errors of 2.11, 9.43, 1.62 and 2.34 cm;
pooled RMS is 5.09 cm, including initial recovery. Completion means remaining
within the shared 30 cm tracking and 1.5 m/s speed guards, not high-precision
tracking in every case. Failed-prefix RMS is not ranked against these full flights.
Final test examples have not been used for predictions or model selection.

New files: `review/full_state_comparison_20261130/` contains white-background
completion/error plots and `diagnosis.json`. Each new checkpoint and its flight
videos are in `training/bc_full_state*_001/` and `evaluation/*_validation/`.
Full-state offline/runtime preprocessing equivalence passed on 12 stored-frame
examples for each checkpoint. The existing visual schema and Isaac pipeline
remain available; visual mode is still the default.

Run a new diagnostic (use new output folders):

```bash
bash Workflow/Learning/run.sh train --version VERSION --output NEW_TRAINING \
  --epochs 60 --seed 777 --skip-test --observation-mode full_state --balance-recovery
bash Workflow/Learning/run.sh evaluate --version VERSION --checkpoint NEW_TRAINING/best.pt \
  --split validation --output NEW_EVALUATION
```

The evaluator reads the checkpoint schema. A full-state checkpoint explicitly
requires physical state; it cannot silently run as a visual-only checkpoint.
Next: determine which gains survive using signals available from real sensors
or estimators (rather than actual rotor/thrust states), then broaden recovery
coverage and use untouched tests once model selection is complete. Isaac native
runtime validation remains pending; no Isaac or real flight was used here.

## Previous visual-only result (2026-11-28)

The recovery dataset was trained locally on CUDA with 17,360 training and 2,875
validation pairs. The four final test episodes were excluded from predictions
and model selection; only structural integrity checks examined their files.

| Run | Epochs / best epoch | Student-only validation completion |
| --- | --- | --- |
| `bc_recovery_001` | 20 / 12 | 0/4; stopped at 1.25–2.15 s |
| `bc_recovery_balanced_001` | 14 / 6 | 0/4; stopped at 1.10–1.70 s |

The first run reduced standardized offline validation MSE from 1.218 to 0.681.
Only 309 of 17,360 training pairs (1.78%) meet the diagnostic recovery criterion:
body-rate command norm above 0.15 rad/s OR position error above 2.5 cm. The
second run used equal-probability recovery/nominal sampling and equal-group
validation MSE for checkpoint selection. Its offline recovery error improved,
but neither student maintained stable closed-loop tracking. No checkpoint is
recommended for deployment. The failure cause remains unisolated; more ordinary
expert frames alone have not resolved it.

Results are under `analytical_nmpc_v3_recovery_20261128/training/` and
`evaluation/*_validation/`. Each run retains source hashes/snapshot, weights,
training history, preprocessing checks, videos and `pipeline_results.png`.
Next diagnosis should check the information available in short RGB/position
histories and add labels at student-visited states (DAgger), rather than assume
that offline action loss establishes control performance. A limited first-round pilot is now implemented; see DAGGER.md above. Native Isaac validation is still pending and its pipeline is intact.

## Historical baseline results (2026-11-16)

The complete collection → training → student-only rollout pipeline runs locally
on the RTX 4060. The first learned policies **are not yet reliable controllers**.
Both retained attempts completed 0/2 test flights, with no expert fallback:

| Attempt | Training | Test seeds | Survived simulated time before 30 cm tracking guard |
| --- | --- | --- | --- |
| `analytical_nmpc_v1 / bc_001` | 30 epochs | 310000, 310001 | 12.15 s, 2.05 s |
| `analytical_nmpc_v2_balanced / bc_balanced_001` | 52 epochs; best validation at 44 | 310002, 310003 | 4.20 s, 1.90 s |

The second run uses balanced per-output target standardization. The first test
seeds were retired as development diagnostics after observing failure; fresh
seeds were collected for the second run. The table is not a paired policy
performance comparison because the test seeds differ. No final held-out
benchmark or sim-to-real claim is made.

The latest version has 8 train / 2 validation / 2 test episodes, containing
5,399 / 1,303 / 1,345 RGB/action pairs. It reuses the first version's 8 training
and 2 validation episodes via relative links. Across both versions there are
14 unique expert episodes and 9,363 pairs. Do not count reused episodes twice.
Both versions retain their source configs, seed split records and original data.

The expert is stable in this small set; the learned student drifts away from the
reference. Distribution shift, limited observation history and model errors are
possible causes; the root cause has not yet been isolated. Offline validation loss decreased but did
not predict closed-loop success. Wider independent episode coverage and explicit
recovery-state labels (e.g. DAgger) are the next priority. This first prototype
is not justification for bulk training or hardware deployment.

## Observation and action contract

- Three RGB frames at 20 Hz, resized to 160 × 90 and stacked chronologically.
- Three Vicon/world XYZ position samples, with the earliest sample repeated at
  episode start. No history crosses an episode boundary.
- Reference at 0, 0.25, 0.5 and 1.0 s: relative position, reference velocity and
  acceleration, sine/cosine of reference yaw, and reference yaw rate.
- Total vector features: 57. Position-history velocity is available implicitly;
  true simulated velocity, orientation, body rates, motor states and randomized
  parameters are NEVER provided to the student network.
- Output: collective thrust along body +Z in N and body XYZ rates in rad/s.
  The ordinary low-level rate loop still uses body rates, as a flight controller
  would; those states are not student-network inputs.

The CNN/MLP has 303,796 parameters and uses no pretrained downloads. Training
normalizes features/actions using training episodes only. Balanced targets use
empirical action standard deviations with a small numerical floor. Validation
selects the checkpoint; test episodes are evaluated after selection. Test image
ablation is diagnostic, not evidence of robust visual understanding.

The shared `observations.py` contract and `StudentActor.command(rgb, position,
reference_horizon)` allow a later Isaac adapter to use exactly the same policy
interface. No native Isaac student controller has been deployed by this work.

## Entry points

Run from the repository root. `run.sh` activates the existing 3DGUT environment,
sets CPU math threads to one, and uses local CUDA for rendering/training.

For a NEW prepared version and uncollected seeds assigned to its manifest:

```bash
bash Workflow/Learning/run.sh prepare --version NEW_VERSION \
  --train-seeds 410000 410001 410002 410003 \
  --validation-seeds 510000 510001 --test-seeds 610000 610001
bash Workflow/Learning/run.sh collect --version NEW_VERSION --split train --seeds SEED_1 SEED_2
bash Workflow/Learning/run.sh train --version NEW_VERSION --output NEW_TRAINING_FOLDER --epochs 60 --skip-test
bash Workflow/Learning/run.sh evaluate --version NEW_VERSION --checkpoint BEST_PT --split validation --output NEW_EVALUATION_FOLDER
bash Workflow/Learning/run.sh report --version NEW_VERSION --training TRAINING_FOLDER --evaluation EVALUATION_FOLDER
```

`prepare` freezes the default local configuration and rejects an existing version.
Use `--config PATH` to freeze a reviewed alternative. Collect **every assigned seed
in all three splits** before training; the example seed list illustrates the
commands, not a sufficient training-set size. The loader verifies the frozen
file's hash, exact per-episode configuration, RGB checksums and disjoint seeds.
The current policy schema requires 20 Hz observations and 21 reference states;
changing those requires a new observation schema and matching model, rather than
silently using the old checkpoints.

Existing episode/output directories are rejected rather than overwritten.
Do not rerun collect against existing seed folders. Frozen `config.json` is
read-only and hash-checked; use a new version for new conditions or data splits.

To inspect the latest run without rerunning anything:

```text
data/scene_20261025_200034/learning/analytical_nmpc_v2_balanced/
  config.json, version.json, dataset_index.json
  episodes/{train,validation,test}/seed_*/
  training/bc_balanced_001/{best.pt,last.pt,history.json,training_summary.json}
  evaluation/bc_balanced_001_test/{evaluation_summary.json,pipeline_results.png}
  evaluation/bc_balanced_001_test/seed_*/{student_rollout.mp4,trajectory.jsonl,summary.json}
```

`check_checkpoint.py` verifies disjoint seeds, causal episode histories and
identical training/runtime predictions for the same stored RGB observations.
`test_pipeline.py` checks feature boundaries and action units.

## Scope and preserved work

Collection uses the existing 3DGUT checkpoint and candidate camera alignment.
Images are stored at 320 × 180 as JPEG quality 95; evaluation renders raw RGB
then applies the same resize/history contract. Interface tests verify the same
stored-frame preprocessing, not exact equality between JPEG and uncompressed RGB.

The figure eight is 0.6 × 0.6 m, 30–33 s plus settling. Mild initial-state,
route/heading/altitude, mass/inertia, motor and disturbance randomization is
enabled. Nominal mass is always 0.87 kg; sampled actual mass varies ±2% during
these tests. Appearance augmentation is disabled in this initial development set.
Other hardware coefficients remain inherited source parameters. Scene fidelity,
physical camera mounting and real-airframe identification remain provisional.

Failed rollouts stop at a 30 cm tracking-error or 1.5 m/s speed guard. Their RMS
covers only the survived prefix and must not be compared as completed-flight RMS.
No MPC fallback, pose reset or hidden expert correction rescues the student.
Original Campaign 1/2 data and the new native motor/PhysX backend are intact.

## Next training experiment

The professor's setup is preserved: the analytical prediction model designs the
NMPC expert, while the actual plant produces the state and camera pose. Locally,
that plant is the supplied motor/RK4 model. When Isaac is available, PhysX will
integrate the body with the supplied rotor forces; the expert and action units
remain the same. The new native adapter still requires its documented runtime
checks before collecting training data.

Do not simply repeat the two failed behavior-cloning runs on the same narrow
expert distribution. First collect a new development version with deliberate,
bounded recovery states and verify that the expert can recover. Then expand
independent routes, durations, headings/altitudes and appearance conditions within
reliable scene coverage. Use validation-seed **student-only closed-loop success**
to assess changes. Keep a fresh test set untouched until model selection ends.
If behavior cloning still drifts, add expert labels at student-visited states
through dataset aggregation (DAgger); the limited first-round collector is documented in DAGGER.md.
Only scale collection after recovery and closed-loop checks pass. A falling
offline action loss alone is insufficient.

## Recovery collection profile

`configs/analytical_nmpc_recovery.json` expands initial position errors to
±0.10 m per axis, velocity errors to ±0.12 m/s, roll/pitch to ±5°, and initial
yaw error to ±10°. Route width/height scale together from 0.85 to 1.15 around
0.6 m; duration varies from 30 to 37.5 s, followed by 2 s settling. Route center
varies ±5 cm in XY, altitude ±10 cm around 1.2 m and heading ±10°. Mild RGB
brightness/contrast/saturation/gamma, blur, noise and channel gains are enabled.
The existing mild mass/inertia/motor/wind variations remain enabled.

These are **initial-state recovery examples**. There are no mid-flight state
teleports, student-visited DAgger labels or randomized obstacle geometries.
Position acceptance is 25 cm throughout, tightening to 5 cm after 5 s. Images
and expert actions are paired before each physics interval; the labels remain
thrust in N and body XYZ rates in rad/s. Actual full motor/RK4 dynamics generate
camera pose. This collection does not use Isaac.

Run the CPU recovery gate before rendering a changed profile:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python Workflow/Learning/recovery_check.py \
  --config Workflow/Learning/configs/analytical_nmpc_recovery.json \
  --seeds 710000 710001 710002 710003 --output NEW_RECOVERY_CHECK_FOLDER
```

Use `prepare --config Workflow/Learning/configs/analytical_nmpc_recovery.json`
for a new version, then the ordinary split collection commands. After every
assigned episode is collected, generate the full audit and training-only review:

```bash
python Workflow/Learning/review_dataset.py --version NEW_VERSION
```

The review checks every split but plots and previews training episodes only.
Passing these gates establishes expert/data consistency, not student success or
real-airframe validity. Keep final test seeds out of policy/model selection.


Completed development collection: `data/scene_20261025_200034/learning/analytical_nmpc_v3_recovery_20261128`.
All 32 episodes and 23,024 image/action pairs passed full audit: 24/4/4 episodes
and 17,360/2,875/2,789 pairs in train/validation/test. Expert pooled pre-action
position RMS is 1.033 cm, including initial errors; the worst post-action error
after 5 s is 0.829 cm. These are expert metrics, not student performance.
The version occupies approximately 740 MiB including filesystem allocation,
source snapshot and reviews. Its `README.md` lists images, plots and pilot video.
Two students have now been trained on this version; both failed all four validation
flights. See the latest-result section above. Final test rollouts remain unused.


During development, `train --skip-test` avoids loading test examples into the
network; `evaluate --split validation` and `check_checkpoint.py --split validation`
keep runtime checks on the validation split. Omitting `--skip-test` retains the
original offline test evaluation behavior. `--balance-recovery` changes sampling
and checkpoint selection; it does not change the student observation schema or
add privileged state inputs. It is separate from per-output action standardization,
which is used in both current runs. Sampling labels/states define training weights
only; they do not become policy inputs. Keep each experiment in a new output folder.

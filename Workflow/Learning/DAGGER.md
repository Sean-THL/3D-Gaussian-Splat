# First DAgger pilot

This is one local, expert-supervised aggregation round for the **visual student**.
It follows the expert-label aggregation idea of [Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html),
with additional automatic expert overrides. It is not a human-intervention system,
a general multi-round driver, or a guarantee of recovery/sim2real performance.

## What was executed

The failing ordinary visual checkpoint `bc_recovery_001/best.pt` visited states
under a random student/expert mixture on **training seeds 410000–410003 only**.
Every 50 ms the collector:

1. Saves the current RGB, position and reference. The student sees the decoded
   stored augmented JPEG, matching the training preprocessing/history.
2. Queries NMPC at that same actual state for the supervised target.
3. Chooses which command to apply: 50% expert probability outside supervision.
4. Uses expert control if error >12 cm, speed >0.5 m/s, tilt >25° or altitude <0.6 m.
   Hysteresis exits below 4 cm, 0.2 m/s and 5° after at least 0.5 s in takeover.
5. Advances the supplied motor/RK4 plant at 200 Hz; there are no pose resets.

The next NMPC solve uses the **previously applied command** for its input-change
penalty. Its previous desired action is not incorrectly treated as applied when
the student controlled that interval.

Top-level `action_thrust_n` and `action_body_rates_rad_s` are always the **expert
label**. `dagger.student_action`, `expert_action`, `executed_action`,
`executed_source`, `previous_executed_action` and the initial-student checkpoint
hash are recorded separately. Audits verify their identities and position/command
continuity. The extra fields never become visual-student inputs.

The hard collection guard is 30 cm position error / 1.5 m/s speed. If a mixture
flight stops there, its already valid expert-labeled prefix can be retained:
`summary.status=passed` refers to label integrity, while `rollout_status` and
`completed_requested_flight` separately describe execution. Solver exceptions or
invalid labels mark the episode failed and exclude it. Mixture collection is not
subject to the original expert-only 5 cm-after-recovery trajectory gate; the
purpose is to label off-trajectory states. No failure is presented as a successful
student-only flight.

## Observed result

All four mixture flights completed, with **2,948 labels**: 1,480 student actions
and 1,468 expert-mixture actions were applied. The safety override did not activate
in these flights (its logic has unit coverage). The 50% expert mixture kept
post-5-second position error below 1.07 cm, so exposure to severe learner-only
drift was limited.

The new version references the original v3 episodes and aggregates the four new
folders: **20,308 train pairs**, 2,875 validation and 2,789 test. The 28 training
rollouts represent **24 unique initial-condition seeds**, not 28 independent
conditions. Train/validation/test remain disjoint. Every added episode resets
image/position histories; valid labels from the previous episode cannot cross
the history boundary.

Retraining used the same 303,796-parameter visual network, no privileged state,
recovery-balanced sampling, seed 777 and a 60-epoch cap. It stopped at 14 epochs,
best epoch 6. A 24,000-image cache was used for this bounded dataset (about 1 GB
of decoded RGB); the public default remains 256 frames for large datasets.

| Visual policy | Completed student-only validation | Times before stop, seed order 510000–510003 |
| --- | --- | --- |
| Original recovery-balanced BC | 0/4 | 1.60, 1.10, 1.70, 1.40 s |
| First DAgger aggregation | 0/4 | 2.20, 1.20, 1.15, 3.80 s |

These student-only evaluations used zero expert calls/overrides and the original
30 cm / 1.5 m/s limits. Failed-prefix RMS is not a full-flight accuracy score.
Action normalization is refitted on the aggregate, so standardized loss magnitudes
across datasets should not be directly ranked; physical action MAE and matched
closed-loop outcomes are retained. No final test predictions or remote runs were
performed. The pilot validates data/label separation, but does not demonstrate
stable visual control. It cannot establish that DAgger generally fails.

## Files and local commands

Version: `data/scene_20261025_200034/learning/analytical_nmpc_v5_dagger_20261201`.

- `episodes/`: relative links to the original expert splits; originals are unchanged.
- `dagger/round_001/settings.json`: frozen mixture/supervisor/checkpoint settings.
- `dagger/round_001/seed_*/`: new expert-labeled mixture traces and RGB.
- `training/bc_dagger_001/`: best/last weights, loss history and summary.
- `evaluation/bc_dagger_001_validation/`: student-only failures, videos and plots.
- `review/dagger_comparison/`: loss, validation errors, action-source plots and JSON.

To prepare another **fresh first-round** pilot from an expert-only base:

```bash
bash Workflow/Learning/run.sh dagger prepare --base BASE_VERSION --version NEW_VERSION \
  --checkpoint VISUAL_STUDENT_PT --seeds TRAIN_SEED_1 TRAIN_SEED_2
bash Workflow/Learning/run.sh dagger collect --version NEW_VERSION
bash Workflow/Learning/run.sh train --version NEW_VERSION --output NEW_TRAINING_FOLDER \
  --epochs 60 --seed 777 --skip-test --balance-recovery --image-cache-size 24000
bash Workflow/Learning/run.sh evaluate --version NEW_VERSION \
  --checkpoint NEW_TRAINING_FOLDER/best.pt --split validation --output NEW_EVALUATION_FOLDER
```

Collection verifies/skips completed DAgger episodes, refuses partial attempts,
and never overwrites old versions. Automatic multi-round beta schedules and
preservation/selection across multiple DAgger rounds are **not implemented**;
the initializer rejects a DAgger base to prevent silently dropping old rounds.

## Run training remotely, then disconnect

Nothing was started on the remote machine by this pilot. Copy the v3 base and v5
version together (preserve relative symlinks), plus any missing scene/calibration
assets. Git pushes code/reports, not data or weights. Remote environment/assets
have not been checked in this session.

On the remote host, assuming tmux is installed and the copied data is present:

```bash
cd ~/Seans_Project/DASC/3D-Gaussian-Splat
git pull --ff-only
tmux new -s drone-training
export PATH="$HOME/anaconda3/bin:$PATH"
export SIMULATION_ENV="$HOME/anaconda3/envs/3dgrut"
DATASET="$PWD/data/scene_20261025_200034/learning/analytical_nmpc_v5_dagger_20261201"
bash Workflow/Learning/run.sh status --version "$DATASET"
bash Workflow/Learning/run.sh train --version "$DATASET" \
  --output "$DATASET/training/bc_dagger_remote_001" --epochs 60 --seed 777 \
  --skip-test --balance-recovery --image-cache-size 24000
```

`run.sh` supports either a virtualenv or `conda run --prefix` through
`SIMULATION_ENV`. The local virtualenv path and Conda dispatch were checked;
the latter used a stub, not a remote runtime test. Adjust installation paths to
the actual host. Use a new output folder if the named run already exists.

Detach with **Ctrl+B, then D**, then disconnect SSH. To check later:

```bash
ssh tk@141.212.76.61
tmux attach -t drone-training
```

The remote host must stay powered and awake. A plain foreground SSH command is
not a persistent job. Training must read data stored on the remote host, rather
than relying on the local laptop remaining connected.

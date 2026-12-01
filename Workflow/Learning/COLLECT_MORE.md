# Collect the expanded local dataset

The December 1 plan is **800 train + 100 validation + 100 test flights** with fresh
seeds. It uses the verified v3 analytical NMPC recovery profile and the supplied
full motor/RK4 plant. Isaac and existing datasets are unchanged. This expands
independent initial states and episode conditions; it does not add DAgger,
mid-flight disturbances, new scenes or randomized obstacle geometry.

| Split | Seeds (inclusive) | Flights |
| --- | --- | --- |
| Train | 810000–810799 | 800 |
| Validation | 820000–820099 | 100 |
| Test | 830000–830099 | 100 |

Configuration is frozen in the version directory. The seed ranges and source
configuration are specified in `campaigns/v4_scale_20261201.json`; a checksum and
copy are retained in the version. Seed lists cannot be edited in place. Create a
new version for a changed plan/configuration.

## On this laptop

The version is already prepared. From a normal local terminal:

```bash
cd /home/robin/Seans_Project/DASC/Gaussian_Splat
DATASET="$PWD/data/scene_20261025_200034/learning/analytical_nmpc_v4_scale_20261201"
bash Workflow/Learning/run.sh status --version "$DATASET"
```

To collect a small batch of **three NEW training flights**:

```bash
bash Workflow/Learning/run.sh collect --version "$DATASET" --split train --resume --limit 3
bash Workflow/Learning/run.sh review --version "$DATASET" --partial --output "$DATASET/pilot_review"
```

`--limit` counts new episodes, so repeating that command collects the next three;
it does not rerun the original three. To inspect/verify just the original pilots:

```bash
bash Workflow/Learning/run.sh collect --version "$DATASET" --split train \
  --seeds 810000 810001 810002 --resume
```

`--resume` skips an existing passed episode only after checking configuration,
identity, sample count and its complete structural/image-checksum audit. It
refuses to overwrite failed, partial or corrupted data.

## Collect the remaining campaign

After reviewing the pilot images and flight tracking:

```bash
bash Workflow/Learning/collect_campaign.sh "$DATASET"
```

This runs train, validation and test collection sequentially, skipping verified
completed episodes, and then runs the full integrity audit and training preview.
It stops on the first failure. Logs are saved in `$DATASET/logs/` with unique
timestamps. It never launches neural-network training or final test predictions.

For only the next 50 training flights:

```bash
bash Workflow/Learning/run.sh collect --version "$DATASET" --split train --resume --limit 50
```

Check progress in a second terminal after setting `DATASET` there too:

```bash
bash Workflow/Learning/run.sh status --version "$DATASET"
```

Keep the collection terminal open and prevent laptop sleep while collecting.
For a long run, use an existing terminal multiplexer such as tmux if available.
Do not run two collectors against the same seed folders, or edit collection
code/frozen settings while collecting. A changed simulation setup needs a new
dataset version.

## If interrupted or failed

Passed episodes are preserved. Rerunning the campaign verifies/skips them. A
partial/failed seed folder blocks resume so a bad attempt cannot be silently
overwritten. Inspect its `failure.json` if present and the collection log. A
power interruption may leave no failure marker; status calls it
`active_or_incomplete`. Resolve/retain that attempt before retrying; do not delete
failed data or change seed assignments to hide failures. If collection settings
need correction, prepare a new version.

For an interruption or hardware problem, after the collector has stopped and you
have inspected the attempt, archive that seed folder before retrying. Replace
the example split/seed with the one reported by status:

```bash
FAILED_SPLIT=train
FAILED_SEED=810003
mkdir -p "$DATASET/attempts"
mv -n -- "$DATASET/episodes/$FAILED_SPLIT/seed_$FAILED_SEED" \
  "$DATASET/attempts/${FAILED_SPLIT}_seed_${FAILED_SEED}_$(date -u +%Y%m%dT%H%M%S_%NZ)"
bash Workflow/Learning/collect_campaign.sh "$DATASET"
```

The failed files are retained; the same planned seed is recollected. Do not use
repeated retries to hide expert tracking failures. A configuration/code correction
that changes the simulation should get a new dataset version.

## Where the data and previews go

```text
analytical_nmpc_v4_scale_20261201/
  config.json, version.json, campaign_plan.json
  episodes/{train,validation,test}/seed_*/
    rgb/                      JPEG observations
    rgb_actions.jsonl         synchronized state/reference/expert labels
    episode_parameters.json   sampled initial state and physical conditions
    telemetry.csv, summary.json, dataset_metadata.json, dataset_count.json
  logs/                       pilot and campaign logs
  pilot_review/               partial review; does not certify the full campaign
  review/                     complete audit/overview after all flights finish
```

A partial review writes `dataset_index_partial.json`; it never creates the full
training index. Training still requires all assigned episodes to pass.

At 20 Hz, the plan is approximately 640,000–790,000 image/action pairs. Previous
local measurements suggest roughly 20–30 GB and several hours for all 1,000
flights; these are estimates and depend on hardware, load and failures. No large
run is started by preparing the plan. The image loader now decodes on demand
with a bounded 256-frame cache (about 11 MB per dataset instance), verifies each
loaded image checksum, and keeps causal three-frame preprocessing unchanged.
Metadata/features remain in memory. This prevents storing all decoded RGB in
RAM, but does not guarantee training throughput or policy success.

The natural recovery-frame fraction may remain small. More independent flights
increase recovery diversity; recovery-balanced sampling remains a separate
training option. Larger data does not resolve unavailable student observations.

## Recreate on another checkout

Generated data is ignored by Git. On a checkout with the required scene,
calibration, renderer assets and local CUDA environment, prepare a new empty
version first:

```bash
bash Workflow/Learning/run.sh prepare --version "$DATASET" \
  --plan Workflow/Learning/campaigns/v4_scale_20261201.json
```

Preparation refuses an existing directory. `run.sh` activates
`${SIMULATION_ENV:-$HOME/tools/3dgrut/.venv}`; use a compatible environment path
through `SIMULATION_ENV` when the installation differs.

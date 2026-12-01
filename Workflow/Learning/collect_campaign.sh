#!/usr/bin/env bash
# Sequential local GPU collection. Verified completed episodes are skipped.
set -euo pipefail
learning_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset_dir="$(realpath -- "${1:?Usage: bash Workflow/Learning/collect_campaign.sh DATASET_FOLDER}")"
if [[ $# -ne 1 ]]; then echo 'Pass exactly one prepared dataset folder' >&2; exit 2; fi
cd "$learning_dir/../.."
mkdir -p "$dataset_dir/logs"
campaign_stamp="$(date -u +%Y%m%dT%H%M%S_%NZ)"
for split in train validation test; do
  bash "$learning_dir/run.sh" collect --version "$dataset_dir" --split "$split" --resume \
    2>&1 | tee "$dataset_dir/logs/${campaign_stamp}_${split}.log"
done
bash "$learning_dir/run.sh" review --version "$dataset_dir"
"${SIMULATION_ENV:-$HOME/tools/3dgrut/.venv}/bin/python" - "$dataset_dir" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'version.json';record=json.loads(p.read_text())
if record['status'] in ('prepared','collection_in_progress'):
    record.update(status='collected_and_audited',dataset_audit='review/dataset_review.json')
    temporary=p.with_suffix('.json.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(p)
PY
bash "$learning_dir/run.sh" status --version "$dataset_dir"

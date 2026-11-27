#!/usr/bin/env python3
"""Create a fresh local dataset version without overwriting previous runs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from Workflow.Learning.integrity import validate_config


def prepare(version, config_path, splits):
    config = json.loads(Path(config_path).read_text())
    validate_config(config)
    seeds = [seed for group in splits.values() for seed in group]
    if (set(splits) != {'train', 'validation', 'test'}
            or any(not group for group in splits.values())
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Three nonempty, disjoint lists of nonnegative seeds required')
    raw = (json.dumps(config, indent=2) + '\n').encode()
    record = dict(schema_version=1, status='prepared', nominal_mass_kg=.87,
                  expert='nmpc', physics_backend='dev_quad_motor_rk4',
                  config_sha256=hashlib.sha256(raw).hexdigest(), splits=splits,
                  purpose='Local analytical development; no hardware or PhysX validation claim.')
    version = Path(version)
    version.mkdir(parents=True, exist_ok=False)
    (version / 'config.json').write_bytes(raw)
    (version / 'config.json').chmod(0o444)
    (version / 'version.json').write_text(json.dumps(record, indent=2) + '\n')
    for split in splits:
        (version / 'episodes' / split).mkdir(parents=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('analytical_nmpc_local.json'))
    for split in ('train', 'validation', 'test'):
        parser.add_argument('--' + split + '-seeds', type=int, nargs='+', required=True)
    args = parser.parse_args()
    splits = {split: getattr(args, split + '_seeds') for split in ('train', 'validation', 'test')}
    print(json.dumps(prepare(args.version, args.config, splits), indent=2))


if __name__ == '__main__':
    main()

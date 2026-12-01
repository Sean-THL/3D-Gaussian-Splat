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


def prepare_from_plan(version,plan_path):
    raw=Path(plan_path).read_bytes();plan=json.loads(raw)
    if plan.get('schema_version')!=1:raise ValueError('Unsupported campaign plan schema')
    if set(plan['seed_ranges'])!={'train','validation','test'}:raise ValueError('Three seed ranges required')
    splits={}
    for split,bounds in plan['seed_ranges'].items():
        start,count=bounds['start'],bounds['count']
        if type(start) is not int or type(count) is not int or start<0 or count<1:
            raise ValueError('Seed range start/count must be nonnegative/positive integers')
        splits[split]=list(range(start,start+count))
    record=prepare(version,ROOT/plan['config'],splits)
    path=Path(version)/'campaign_plan.json';path.write_bytes(raw);path.chmod(0o444)
    record.update(campaign_plan_sha256=hashlib.sha256(raw).hexdigest(),planned_episodes=sum(map(len,splits.values())))
    (Path(version)/'version.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--plan',type=Path,help='Campaign plan with frozen config and explicit split seed ranges')
    for split in ('train', 'validation', 'test'):
        parser.add_argument('--' + split + '-seeds', type=int, nargs='+')
    args = parser.parse_args()
    splits = {split: getattr(args, split + '_seeds') for split in ('train', 'validation', 'test')}
    if args.plan:
        if args.config or any(splits.values()):parser.error('--plan cannot be combined with --config or seed lists')
        record=prepare_from_plan(args.version,args.plan)
    else:
        if not all(splits.values()):parser.error('Provide --plan or all three split seed lists')
        record=prepare(args.version,args.config or Path(__file__).with_name('analytical_nmpc_local.json'),splits)
    if args.plan:
        print(json.dumps(dict(version=str(args.version),planned_episodes=record['planned_episodes'],splits={k:dict(count=len(v),first_seed=v[0],last_seed=v[-1]) for k,v in record['splits'].items()},config_sha256=record['config_sha256']),indent=2))
    else:print(json.dumps(record,indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Lightweight collection progress; a full data audit is a separate operation."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Learning.integrity import load_version


def collection_status(version):
    record,_=load_version(version);result={};problems=[]
    for split,seeds in record['splits'].items():
        targets=[(seed,Path(version)/'episodes'/split/f'seed_{seed}') for seed in seeds]
        if split=='train':
            for stage in record.get('dagger_rounds',[]):targets.extend((seed,Path(version)/stage['folder']/f'seed_{seed}') for seed in stage['seeds'])
        counts=dict(planned=len(targets),unique_seed_conditions=len(set(seed for seed,_ in targets)),passed=0,pending=0,failed=0,incomplete=0,pairs=0)
        for seed,folder in targets:
            if not folder.exists():counts['pending']+=1;continue
            if (folder/'failure.json').exists():
                counts['failed']+=1;problems.append(dict(split=split,seed=seed,status='failed'));continue
            try:summary=json.loads((folder/'summary.json').read_text())
            except (FileNotFoundError,json.JSONDecodeError):
                counts['incomplete']+=1;problems.append(dict(split=split,seed=seed,status='active_or_incomplete'));continue
            if summary.get('status')=='passed':
                counts['passed']+=1;counts['pairs']+=summary['samples']
            else:counts['failed']+=1;problems.append(dict(split=split,seed=seed,status='not_passed'))
        result[split]=counts
    return dict(splits=result,problems=problems,complete=all(r['passed']==r['planned'] for r in result.values()),
                note='Counts use recorded completion markers; run review for full integrity audit. Active and interrupted episodes are not distinguished. Data completion is not policy success.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True)
    args=p.parse_args();print(json.dumps(collection_status(args.version),indent=2))


if __name__=='__main__':main()

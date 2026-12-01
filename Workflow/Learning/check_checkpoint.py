#!/usr/bin/env python3
"""Verify causal episode histories and identical stored-frame train/runtime preprocessing."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Learning.data import EpisodeDataset
from Workflow.Learning.evaluate import StudentActor
from Workflow.Learning.observations import HISTORY
from Workflow.Simulation.figs.dynamics import State
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--split',choices=['validation','test'],default='test');args=p.parse_args()
    torch.set_num_threads(2)
    index=json.loads((args.version/'dataset_index.json').read_text())
    split_seeds=[set(e['seed'] for e in entries) for entries in index['splits'].values()]
    assert all(not a.intersection(b) for i,a in enumerate(split_seeds) for b in split_seeds[i+1:])
    folders=[e['folder'] for entries in index['splits'].values() for e in entries]
    assert len(set(folders))==len(folders)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    mode=checkpoint.get('observation_mode','visual')
    ds=EpisodeDataset(args.version,index,args.split,mode)
    for i,h in enumerate(ds.histories):
        assert all(j<=i and ds.identities[j][0]==ds.identities[i][0] for j in h)
    offset=0;checked=0
    for entry in index['splits'][args.split]:
        actor=StudentActor(checkpoint,torch.device('cpu'));folder=args.version/entry['folder']
        rows=[json.loads(line) for line in (folder/'rgb_actions.jsonl').read_text().splitlines()]
        for local,row in enumerate(rows[:3]):
            with Image.open(folder/row['image']) as image:rgb=np.asarray(image.convert('RGB')).copy()
            privileged={}
            if mode=='full_state':
                privileged['state']=State(np.array(row['position_m']),np.array(row['velocity_m_s']),Rotation.from_quat(row['quaternion_xyzw']),np.array(row['observed_body_rates_rad_s']),row['observed_aerodynamic_thrust_n'],np.array(row['observed_motor_speeds_rad_s']))
            thrust,rates,raw=actor.command(rgb,row['position_m'],row['reference_horizon'],**privileged)
            images,features,action=ds[offset+local]
            with torch.no_grad():
                expected=(actor.model(images[None].float()/127.5-1,(features[None]-actor.fm)/actor.fs)[0]*actor.astd+actor.am).numpy()
            np.testing.assert_allclose(raw,expected,rtol=1e-5,atol=1e-7);checked+=1
        assert list(ds.histories[offset])==[offset]*HISTORY
        offset+=len(rows)
    result=dict(status='passed',split=args.split,causal_histories=len(ds),paired_preprocessing_examples=checked,split_seeds_disjoint=True,checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        note='Stored decoded RGB gives identical offline/runtime preprocessing and action predictions. This verifies wiring, not policy stability or uncompressed-vs-JPEG equivalence.')
    (args.checkpoint.parent/'interface_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

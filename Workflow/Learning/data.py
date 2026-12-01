"""Episode-disjoint RGB-history dataset and integrity-checked manifest."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from Workflow.Simulation.audit_dataset import audit_episode
from Workflow.Learning.observations import HISTORY,IMAGE_WH,vector_features,encode_action,full_state_features,observation_spec
from Workflow.Learning.integrity import load_version


def build_index(version):
    version=Path(version);record,config=load_version(version)
    seen=set();splits={}
    for split,seeds in record['splits'].items():
        entries=[]
        for seed in seeds:
            if seed in seen:raise ValueError('Seed leakage between splits')
            seen.add(seed);folder=version/'episodes'/split/f'seed_{seed}'
            summary=json.loads((folder/'summary.json').read_text())
            if summary['status']!='passed':raise ValueError('Episode did not pass collection')
            parameters=json.loads((folder/'episode_parameters.json').read_text())
            if parameters['seed']!=seed or parameters['physics_backend']!='dev_quad_motor_rk4':raise ValueError('Episode identity/backend mismatch')
            actual=json.loads((folder/'config.json').read_text())
            expected=dict(config,seed=seed)
            if actual!=expected:raise ValueError('Episode configuration differs from frozen version')
            metadata=json.loads((folder/'dataset_metadata.json').read_text())
            if not np.isclose(metadata['control_dt_s'],.05,rtol=0,atol=1e-12):raise ValueError('Episode violates student timing contract')
            audit=audit_episode(folder);path=folder/'rgb_actions.jsonl'
            entries.append(dict(seed=seed,folder=str(folder.relative_to(version)),samples=audit['samples'],jsonl_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        splits[split]=entries
    result=dict(splits=splits,config_sha256=record['config_sha256'],nominal_mass_kg=config['vehicle']['mass_kg'])
    (version/'dataset_index.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


class EpisodeDataset(Dataset):
    def __init__(self,version,index,split,observation_mode='visual'):
        observation_spec(observation_mode)
        self.version=Path(version);self.images=[];self.features=[];self.actions=[];self.histories=[]
        config=json.loads((self.version/'config.json').read_text());vehicle=config['vehicle']
        self.identities=[]
        for episode in index['splits'][split]:
            folder=self.version/episode['folder'];path=folder/'rgb_actions.jsonl'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=episode['jsonl_sha256']:raise ValueError('Recorded labels changed')
            rows=[json.loads(line) for line in path.read_text().splitlines()];start=len(self.images)
            for i,row in enumerate(rows):
                with Image.open(folder/row['image']) as image:
                    self.images.append(np.asarray(image.convert('RGB').resize(IMAGE_WH,Image.Resampling.BILINEAR)).copy())
                local=[max(0,i-(HISTORY-1-j)) for j in range(HISTORY)]
                self.histories.append([start+j for j in local])
                features=vector_features([rows[j]['position_m'] for j in local],row['reference_horizon'])
                if observation_mode=='full_state':
                    features=full_state_features(features,row['velocity_m_s'],row['quaternion_xyzw'],
                        row['observed_body_rates_rad_s'],row['observed_motor_speeds_rad_s'],
                        row['observed_aerodynamic_thrust_n'],vehicle)
                self.features.append(features)
                self.actions.append(encode_action(row['action_thrust_n'],row['action_body_rates_rad_s'],vehicle['mass_kg'],vehicle['gravity_m_s2'],vehicle['max_body_rate_rad_s']))
                self.identities.append((episode['seed'],i))
        self.images=np.asarray(self.images,dtype=np.uint8);self.features=np.asarray(self.features,dtype=np.float32);self.actions=np.asarray(self.actions,dtype=np.float32)
        self.histories=np.asarray(self.histories,dtype=np.int64)

    def __len__(self):return len(self.actions)

    def __getitem__(self,index):
        images=self.images[self.histories[index]].transpose(0,3,1,2).reshape(HISTORY*3,IMAGE_WH[1],IMAGE_WH[0]).copy()
        return torch.from_numpy(images),torch.from_numpy(self.features[index]),torch.from_numpy(self.actions[index])

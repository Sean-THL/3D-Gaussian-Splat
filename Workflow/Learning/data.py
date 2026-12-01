"""Episode-disjoint RGB-history dataset and integrity-checked manifest."""
import hashlib,json
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from Workflow.Simulation.audit_dataset import audit_episode
from Workflow.Learning.observations import HISTORY,IMAGE_WH,vector_features,encode_action,full_state_features,observation_spec
from Workflow.Learning.integrity import load_version


def build_index(version,allow_incomplete=False):
    version=Path(version);record,config=load_version(version)
    seen=set();splits={};missing=[]
    for split,seeds in record['splits'].items():
        entries=[]
        for seed in seeds:
            if seed in seen:raise ValueError('Seed leakage between splits')
            seen.add(seed);folder=version/'episodes'/split/f'seed_{seed}'
            if (folder/'failure.json').exists() or not (folder/'summary.json').exists():
                if not allow_incomplete:raise ValueError(f'Missing/incomplete episode: {folder}; collect all assigned seeds before training')
                missing.append(dict(split=split,seed=seed,reason='recorded_failure' if (folder/'failure.json').exists() else 'not_completed'))
                continue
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
    for round_record in record.get('dagger_rounds',[]):
        from Workflow.Learning.dagger import audit_dagger_episode,settings_for,training_seeds_only
        training_seeds_only(record,round_record['seeds']);settings=settings_for(version,round_record)
        for seed in round_record['seeds']:
            folder=version/round_record['folder']/f'seed_{seed}'
            if (folder/'failure.json').exists() or not (folder/'summary.json').exists():
                if not allow_incomplete:raise ValueError(f'Missing/incomplete DAgger episode: {folder}')
                missing.append(dict(split='train_dagger',seed=seed,reason='not_completed'));continue
            summary=json.loads((folder/'summary.json').read_text())
            if summary['status']!='passed' or summary.get('label_integrity')!='passed':raise ValueError('DAgger labels did not pass')
            if json.loads((folder/'config.json').read_text())!=dict(config,seed=seed):raise ValueError('DAgger configuration mismatch')
            parameters=json.loads((folder/'episode_parameters.json').read_text())
            metadata=json.loads((folder/'dataset_metadata.json').read_text())
            if parameters['seed']!=seed or parameters['physics_backend']!='dev_quad_motor_rk4' or metadata['dagger']!=settings:
                raise ValueError('DAgger identity/settings mismatch')
            if not np.isclose(metadata['control_dt_s'],.05,rtol=0,atol=1e-12):raise ValueError('DAgger timing mismatch')
            audit=audit_dagger_episode(folder);path=folder/'rgb_actions.jsonl'
            if audit['samples']!=summary['samples'] or audit['executed_counts']!=summary['executed_counts']:raise ValueError('DAgger count mismatch')
            episode_id=str(folder.relative_to(version))
            splits['train'].append(dict(seed=seed,episode_id=episode_id,folder=episode_id,samples=audit['samples'],jsonl_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),collection_kind='dagger'))
    folders=[str((version/entry['folder']).resolve()) for entries in splits.values() for entry in entries]
    if len(set(folders))!=len(folders):raise ValueError('An episode folder appears more than once in the dataset index')
    result=dict(splits=splits,config_sha256=record['config_sha256'],nominal_mass_kg=config['vehicle']['mass_kg'],collection_complete=not missing,missing_episodes=missing)
    index_name='dataset_index_partial.json' if allow_incomplete else 'dataset_index.json'
    (version/index_name).write_text(json.dumps(result,indent=2)+'\n')
    return result


class EpisodeDataset(Dataset):
    def __init__(self,version,index,split,observation_mode='visual',image_cache_size=256):
        observation_spec(observation_mode)
        if type(image_cache_size) is not int or image_cache_size<0:raise ValueError('Nonnegative image cache size required')
        self.version=Path(version);self.image_paths=[];self.image_hashes=[];self.features=[];self.actions=[];self.histories=[]
        self.image_cache_size=image_cache_size;self.image_cache=OrderedDict()
        config=json.loads((self.version/'config.json').read_text());vehicle=config['vehicle']
        self.identities=[]
        for episode in index['splits'][split]:
            folder=self.version/episode['folder'];path=folder/'rgb_actions.jsonl'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=episode['jsonl_sha256']:raise ValueError('Recorded labels changed')
            rows=[json.loads(line) for line in path.read_text().splitlines()];start=len(self.image_paths)
            for i,row in enumerate(rows):
                self.image_paths.append(folder/row['image']);self.image_hashes.append(row['image_sha256'])
                local=[max(0,i-(HISTORY-1-j)) for j in range(HISTORY)]
                self.histories.append([start+j for j in local])
                features=vector_features([rows[j]['position_m'] for j in local],row['reference_horizon'])
                if observation_mode=='full_state':
                    features=full_state_features(features,row['velocity_m_s'],row['quaternion_xyzw'],
                        row['observed_body_rates_rad_s'],row['observed_motor_speeds_rad_s'],
                        row['observed_aerodynamic_thrust_n'],vehicle)
                self.features.append(features)
                self.actions.append(encode_action(row['action_thrust_n'],row['action_body_rates_rad_s'],vehicle['mass_kg'],vehicle['gravity_m_s2'],vehicle['max_body_rate_rad_s']))
                self.identities.append((episode.get('episode_id',episode['seed']),i))
        self.features=np.asarray(self.features,dtype=np.float32);self.actions=np.asarray(self.actions,dtype=np.float32)
        self.histories=np.asarray(self.histories,dtype=np.int64)

    def __len__(self):return len(self.actions)

    def _load_image(self,index):
        if index in self.image_cache:
            self.image_cache.move_to_end(index);return self.image_cache[index]
        raw=self.image_paths[index].read_bytes()
        if hashlib.sha256(raw).hexdigest()!=self.image_hashes[index]:raise ValueError('Recorded image changed')
        with Image.open(BytesIO(raw)) as image:
            pixels=np.asarray(image.convert('RGB').resize(IMAGE_WH,Image.Resampling.BILINEAR)).copy()
        pixels.setflags(write=False)
        if self.image_cache_size:
            self.image_cache[index]=pixels
            if len(self.image_cache)>self.image_cache_size:self.image_cache.popitem(last=False)
        return pixels

    def __getitem__(self,index):
        frames=np.stack([self._load_image(int(i)) for i in self.histories[index]])
        images=frames.transpose(0,3,1,2).reshape(HISTORY*3,IMAGE_WH[1],IMAGE_WH[0]).copy()
        return torch.from_numpy(images),torch.from_numpy(self.features[index]),torch.from_numpy(self.actions[index])

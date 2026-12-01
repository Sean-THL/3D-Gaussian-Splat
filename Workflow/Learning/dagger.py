#!/usr/bin/env python3
"""One expert-supervised DAgger pilot: student-visited states, NMPC labels.

Mixture and hysteretic expert overrides affect executed actions only. Supervised
targets always come from an NMPC solve at the same pre-action state/image.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Learning.integrity import load_version
from Workflow.Simulation.audit_dataset import audit_episode


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_seeds_only(record,seeds):
    if not seeds or len(set(seeds))!=len(seeds) or not set(seeds)<=set(record['splits']['train']):
        raise ValueError('DAgger may use assigned training seeds only')


class Supervisor:
    def __init__(self,settings):self.settings=settings;self.active=False;self.entered=0.

    def choose(self,t,error,speed,tilt,z,rng):
        s=self.settings
        unsafe=error>s['enter_error_m'] or speed>s['enter_speed_m_s'] or tilt>s['enter_tilt_rad'] or z<s['minimum_altitude_m']
        if unsafe and not self.active:self.active=True;self.entered=t
        recovered=error<s['exit_error_m'] and speed<s['exit_speed_m_s'] and tilt<s['exit_tilt_rad'] and z>=s['minimum_altitude_m']
        if self.active and recovered and t-self.entered>=s['minimum_hold_s']:self.active=False
        if self.active:return 'expert_safety'
        return 'expert_mixture' if rng.random()<s['expert_probability'] else 'student'


def settings_for(version,round_record):
    round_path=(Path(version)/round_record['folder']).resolve()
    if not round_path.is_relative_to((Path(version)/'dagger').resolve()):raise ValueError('DAgger round outside its version')
    path=round_path/'settings.json'
    if digest(path)!=round_record['settings_sha256']:raise ValueError('Frozen DAgger settings changed')
    settings=json.loads(path.read_text())
    if not 0<=settings['expert_probability']<=1:raise ValueError('Invalid expert mixture probability')
    if not 0<settings['exit_error_m']<settings['enter_error_m']<settings['hard_error_m']:raise ValueError('Invalid error hysteresis')
    return settings


def audit_dagger_episode(folder):
    base=audit_episode(folder);folder=Path(folder)
    metadata=json.loads((folder/'dataset_metadata.json').read_text())
    if metadata.get('collection_kind')!='dagger_expert_labeled':raise ValueError('Not a DAgger label dataset')
    counts=dict(student=0,expert_mixture=0,expert_safety=0);previous=None
    for line in (folder/'rgb_actions.jsonl').read_text().splitlines():
        row=json.loads(line);d=row['dagger'];expert=np.r_[row['action_thrust_n'],row['action_body_rates_rad_s']]
        if d['label_source']!='nmpc' or d['student_checkpoint_sha256']!=metadata['dagger']['student_checkpoint_sha256']:
            raise ValueError('DAgger label provenance mismatch')
        if not np.allclose(expert,d['expert_action'],rtol=0,atol=1e-12):raise ValueError('Training label is not the recorded expert action')
        actor=d['executed_source']
        if actor not in counts:raise ValueError('Unknown executed-action source')
        for key in ('student_action','executed_action','previous_executed_action'):
            action=np.asarray(d[key],dtype=float)
            if action.shape!=(4,) or not np.isfinite(action).all():raise ValueError('Invalid action record')
            limits=metadata['action_limits']
            if not 0<=action[0]<=limits['max_thrust_n']+1e-7 or np.max(abs(action[1:]))>limits['max_body_rate_rad_s']+1e-7:
                raise ValueError('DAgger action exceeds bounds')
        expected=d['student_action'] if actor=='student' else d['expert_action']
        if not np.allclose(d['executed_action'],expected,rtol=0,atol=1e-12):raise ValueError('Executed action/source mismatch')
        if previous is not None:
            if not np.allclose(d['previous_executed_action'],previous['executed_action'],rtol=0,atol=1e-12):raise ValueError('Incorrect command history')
            if not np.allclose(row['position_m'],previous['next_position_m'],rtol=0,atol=1e-12):raise ValueError('State discontinuity')
        previous=d;counts[actor]+=1
    return {**base,'executed_counts':counts,'label_source':'nmpc','checks':base['checks']+', expert-label identity, executed-action source, causal command/state continuity'}


def prepare(base,version,checkpoint,seeds):
    import torch
    from Workflow.Learning.data import build_index
    base=Path(base).resolve();version=Path(version).resolve();checkpoint=Path(checkpoint).resolve()
    record,_=load_version(base)
    if record.get('dagger_rounds'):raise ValueError('This first-round pilot requires an expert-only base; automatic multi-round aggregation is not implemented')
    build_index(base)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck.get('observation_mode','visual')!='visual':raise ValueError('This pilot targets the visual student only')
    if ck['dataset_index']['config_sha256']!=record['config_sha256']:raise ValueError('Student/base configuration mismatch')
    training_seeds_only(record,seeds)
    version.mkdir(parents=True,exist_ok=False)
    (version/'episodes').mkdir()
    for split in record['splits']:(version/'episodes'/split).symlink_to(os.path.relpath(base/'episodes'/split,version/'episodes'),target_is_directory=True)
    (version/'config.json').write_bytes((base/'config.json').read_bytes());(version/'config.json').chmod(0o444)
    folder=version/'dagger/round_001';folder.mkdir(parents=True)
    settings=dict(iteration=1,student_checkpoint=os.path.relpath(checkpoint,version),student_checkpoint_sha256=digest(checkpoint),
        expert_probability=.5,enter_error_m=.12,exit_error_m=.04,enter_speed_m_s=.5,exit_speed_m_s=.2,
        enter_tilt_rad=float(np.deg2rad(25)),exit_tilt_rad=float(np.deg2rad(5)),minimum_altitude_m=.6,minimum_hold_s=.5,
        hard_error_m=.30,hard_speed_m_s=1.5,student_observation='decoded stored augmented JPEG; same causal position/reference history',
        method='DAgger mixture with expert safety overrides; no human intervention')
    path=folder/'settings.json';path.write_text(json.dumps(settings,indent=2)+'\n');path.chmod(0o444)
    new=dict(schema_version=1,status='dagger_prepared',nominal_mass_kg=.87,expert='nmpc',physics_backend='dev_quad_motor_rk4',
        config_sha256=record['config_sha256'],splits=record['splits'],parent=os.path.relpath(base,version),
        dagger_rounds=[dict(folder='dagger/round_001',seeds=seeds,settings_sha256=digest(path))],
        purpose='One training-only DAgger pilot; original expert data aggregated by reference. Validation/test unchanged.')
    (version/'version.json').write_text(json.dumps(new,indent=2)+'\n')
    return new


def collect(version,seeds=None):
    import torch
    from PIL import Image
    from Workflow.Learning.evaluate import StudentActor
    from Workflow.Simulation.figs.simulator import Simulator
    from Workflow.Simulation.dataset import DemonstrationRecorder
    from Workflow.Simulation.rendering.threedgut import GaussianRenderer
    version=Path(version);record,config=load_version(version);round_record=record['dagger_rounds'][0]
    settings=settings_for(version,round_record);checkpoint=version/settings['student_checkpoint']
    if digest(checkpoint)!=settings['student_checkpoint_sha256']:raise ValueError('Student checkpoint changed')
    seeds=round_record['seeds'] if seeds is None else seeds
    if len(set(seeds))!=len(seeds) or not set(seeds)<=set(round_record['seeds']):raise ValueError('Unassigned DAgger seeds')
    pending=[]
    for seed in seeds:
        folder=version/round_record['folder']/f'seed_{seed}'
        if folder.exists():
            if not (folder/'summary.json').exists():raise FileExistsError(f'Incomplete attempt retained: {folder}')
            audit_dagger_episode(folder);continue
        pending.append(seed)
    if not pending:print('DAgger episodes already audited; nothing to collect.');return
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(checkpoint,map_location=device,weights_only=False);renderer=GaussianRenderer(config['rendering'],ROOT)
    for seed in pending:
        folder=version/round_record['folder']/f'seed_{seed}';folder.mkdir()
        cfg=copy.deepcopy(config);cfg['seed']=seed
        (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        sim=Simulator(cfg);sim.paused=False;expert=sim.controller;actor=StudentActor(ck,device)
        supervisor=Supervisor(settings);rng=np.random.default_rng(np.random.SeedSequence([seed,1,9719]))
        recorder=DemonstrationRecorder(folder,renderer);count=int(np.ceil((sim.route.duration+2)/sim.control_dt))
        (folder/'episode_parameters.json').write_text(json.dumps(sim.episode_parameters,indent=2)+'\n')
        counts=dict(student=0,expert_mixture=0,expert_safety=0);errors=[];rollout_status='completed'
        try:
            for step in range(count):
                state=sim.state;refs=sim.reference_horizon(expert.horizon);error=float(np.linalg.norm(state.position-refs[0,:3]))
                speed=float(np.linalg.norm(state.velocity))
                if error>settings['hard_error_m'] or speed>settings['hard_speed_m_s']:
                    rollout_status='hard_guard_stopped';break
                observation=recorder.capture(sim)
                if step==0:
                    recorder.metadata.update(collection_kind='dagger_expert_labeled',dagger=settings)
                    (folder/'dataset_metadata.json').write_text(json.dumps(recorder.metadata,indent=2)+'\n')
                with Image.open(folder/observation['image']) as image:rgb=np.asarray(image.convert('RGB')).copy()
                student_t,student_rates,_=actor.command(rgb,state.position,refs)
                previous=expert.last_action.copy()
                expert_t,expert_rates=expert.command_horizon(state,refs)
                label=np.r_[expert_t,expert_rates];student=np.r_[student_t,student_rates]
                tilt=float(np.arccos(np.clip(state.orientation.as_matrix()[2,2],-1,1)))
                source=supervisor.choose(sim.time,error,speed,tilt,float(state.position[2]),rng)
                applied=student if source=='student' else label
                row=dict(time_s=sim.time,episode=1,position_m=state.position.tolist(),velocity_m_s=state.velocity.tolist(),
                    quaternion_xyzw=state.orientation.as_quat().tolist(),observed_body_rates_rad_s=state.body_rates.tolist(),
                    observed_motor_speeds_rad_s=state.motor_speeds_rad_s.tolist(),observed_aerodynamic_thrust_n=state.actuator_thrust_n,
                    reference_horizon=refs.tolist(),horizon_dt_s=sim.control_dt,solver=dict(expert.diagnostics),
                    action_type='thrust_body_rates',action_thrust_n=float(expert_t),action_body_rates_rad_s=expert_rates.tolist())
                for _ in range(sim.substeps):sim.state=sim.vehicle.step(sim.state,float(applied[0]),applied[1:],sim.physics_dt)
                sim.time+=sim.control_dt;sim.route_time=min(sim.time,sim.route.duration)
                # The next expert solve penalizes changes from the actually applied command.
                expert.last_action=applied.copy()
                row['dagger']=dict(iteration=1,label_source='nmpc',expert_action=label.tolist(),student_action=student.tolist(),
                    executed_action=applied.tolist(),executed_source=source,previous_executed_action=previous.tolist(),
                    student_checkpoint_sha256=settings['student_checkpoint_sha256'],next_position_m=sim.state.position.tolist(),
                    expert_probability=settings['expert_probability'],error_before_m=error)
                recorder.write(row,observation);counts[source]+=1;errors.append(error)
                if step%100==0:print(f'DAGGER seed={seed} t={sim.time:.1f}s error={error:.3f}m actor={source}',flush=True)
        except Exception as error:
            (folder/'failure.json').write_text(json.dumps(dict(error=str(error),stage='dagger_collection'))+'\n');raise
        finally:recorder.close()
        audit=audit_dagger_episode(folder)
        summary=dict(status='passed',collection_kind='dagger_expert_labeled',label_integrity='passed',rollout_status=rollout_status,
            completed_requested_flight=len(errors)==count,samples=len(errors),executed_counts=counts,audit=audit,
            position_rms_m=float(np.sqrt(np.mean(np.square(errors)))),position_max_m=max(errors),
            source_sha256={str(f.relative_to(ROOT)):digest(f) for f in (ROOT/'Workflow/Learning').glob('*.py')},
            note='Passed means valid expert labels, not successful student control. Guard-stopped prefixes retain valid labels; student actions never become targets.')
        temp=folder/'summary.json.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(folder/'summary.json')
        print(json.dumps(dict(seed=seed,**{k:summary[k] for k in ('samples','rollout_status','executed_counts','position_rms_m')})),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    create=sub.add_parser('prepare');create.add_argument('--base',type=Path,required=True);create.add_argument('--version',type=Path,required=True)
    create.add_argument('--checkpoint',type=Path,required=True);create.add_argument('--seeds',type=int,nargs='+',required=True)
    run=sub.add_parser('collect');run.add_argument('--version',type=Path,required=True);run.add_argument('--seeds',type=int,nargs='+')
    args=p.parse_args()
    if args.command=='prepare':print(json.dumps(prepare(args.base,args.version,args.checkpoint,args.seeds),indent=2))
    else:collect(args.version,args.seeds)


if __name__=='__main__':main()

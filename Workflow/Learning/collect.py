#!/usr/bin/env python3
"""Collect disjoint expert episodes locally; no Isaac or remote host involved."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Simulation.figs.simulator import Simulator
from Workflow.Simulation.dataset import DemonstrationRecorder
from Workflow.Simulation.audit_dataset import audit_episode
from Workflow.Simulation.run import write_telemetry
from Workflow.Learning.integrity import load_version
from Workflow.Learning.recovery_check import acceptance_error


def pending_episode_seeds(version,split,seeds,config,*,resume=False,limit=None):
    """Skip only verified successes; never overwrite partial or failed attempts."""
    if limit is not None and limit<1:raise ValueError('--limit must be positive')
    pending=[]
    for seed in seeds:
        folder=Path(version)/'episodes'/split/f'seed_{seed}'
        if folder.exists():
            if not resume:raise FileExistsError(f'Episode exists: {folder}; use --resume to verify and skip passed episodes')
            summary=folder/'summary.json'
            if (folder/'failure.json').exists() or not summary.exists():
                raise FileExistsError(f'Incomplete/failed episode retained at {folder}; inspect it before retrying. No data overwritten.')
            result=json.loads(summary.read_text())
            if result.get('status')!='passed':raise ValueError(f'Episode did not pass: {folder}')
            if json.loads((folder/'config.json').read_text())!=dict(config,seed=seed):
                raise ValueError(f'Existing episode configuration differs: {folder}')
            parameters=json.loads((folder/'episode_parameters.json').read_text())
            if parameters['seed']!=seed or parameters['physics_backend']!='dev_quad_motor_rk4':
                raise ValueError(f'Existing episode identity differs: {folder}')
            audit=audit_episode(folder)
            if audit['samples']!=result['samples']:raise ValueError(f'Existing episode sample count differs: {folder}')
            print(f'Verified existing {split} seed={seed}; skipping',flush=True)
            continue
        pending.append(seed)
        if limit is not None and len(pending)>=limit:break
    return pending


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--split',choices=['train','validation','test'],required=True);p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--limit',type=int,help='Maximum number of NEW episodes this invocation');args=p.parse_args()
    version,config=load_version(args.version)
    requested=version['splits'][args.split] if args.seeds is None else args.seeds
    if len(set(requested))!=len(requested):raise ValueError('Duplicate collection seeds')
    if not set(requested)<=set(version['splits'][args.split]):raise ValueError('Seeds not assigned to this split')
    seeds=pending_episode_seeds(args.version,args.split,requested,config,resume=args.resume,limit=args.limit)
    if not seeds:
        print('All requested episodes already passed; nothing to collect.',flush=True);return
    print(f'Selected {len(seeds)} new {args.split} episodes',flush=True)
    from Workflow.Simulation.rendering.threedgut import GaussianRenderer
    renderer=GaussianRenderer(config['rendering'],ROOT)
    print('CUDA renderer: '+renderer.device_name,flush=True)
    for seed in seeds:
        folder=args.version/'episodes'/args.split/f'seed_{seed}';folder.mkdir(parents=True)
        cfg=copy.deepcopy(config);cfg['seed']=seed
        (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        sim=None;recorder=None;before=time.perf_counter()
        try:
            sim=Simulator(cfg);sim.paused=False
            (folder/'episode_parameters.json').write_text(json.dumps(sim.episode_parameters,indent=2)+'\n')
            recorder=DemonstrationRecorder(folder,renderer)
            count=int(np.ceil((sim.route.duration+2)/sim.control_dt))
            for step in range(count):
                observation=recorder.capture(sim);sim.advance();row=sim.demonstrations[-1]
                reason=acceptance_error(cfg,sim.time,sim.telemetry[-1]['error_m'])
                if reason:raise RuntimeError(reason)
                recorder.write(row,observation)
                if step%100==0:print(f'{args.split} seed={seed} t={sim.time:.1f}/{count*sim.control_dt:.1f}s',flush=True)
        except Exception as error:
            (folder/'failure.json').write_text(json.dumps(dict(error=str(error),actor='expert'))+'\n');raise
        finally:
            if recorder is not None:recorder.close()
            if sim is not None:write_telemetry(folder/'telemetry.csv',sim.telemetry)
        audit=audit_episode(folder)
        errors=np.array([np.linalg.norm(np.array(r['position_m'])-np.array(r['reference_horizon'][0][:3])) for r in sim.demonstrations])
        result=dict(status='passed',samples=len(errors),position_rms_m=float(np.sqrt(np.mean(errors**2))),position_max_m=float(errors.max()),wall_seconds=time.perf_counter()-before,audit=audit,
            source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for folder_name in ['control','figs','rendering','third_party'] for f in (ROOT/'Workflow/Simulation'/folder_name).rglob('*.py')})
        result['source_sha256'].update({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'Workflow/Learning').glob('*.py')})
        tail=[r['error_m'] for r in sim.telemetry if r['time_s']>=cfg['validation'].get('recovery_after_s',float('inf'))]
        result['max_error_after_recovery_m']=max(tail) if tail else None
        temporary=folder/'summary.json.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(folder/'summary.json')
        print(json.dumps(dict(seed=seed,**{k:result[k] for k in ['samples','position_rms_m','position_max_m','wall_seconds']})),flush=True)


if __name__=='__main__':main()

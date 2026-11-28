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


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--split',choices=['train','validation','test'],required=True);p.add_argument('--seeds',nargs='+',type=int,required=True);args=p.parse_args()
    version,config=load_version(args.version)
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('Duplicate collection seeds')
    if not set(args.seeds)<=set(version['splits'][args.split]):raise ValueError('Seeds not assigned to this split')
    for seed in args.seeds:
        if (args.version/'episodes'/args.split/f'seed_{seed}').exists():raise FileExistsError('Episode already exists; select another attempt/version')
    from Workflow.Simulation.rendering.threedgut import GaussianRenderer
    renderer=GaussianRenderer(config['rendering'],ROOT)
    print('CUDA renderer: '+renderer.device_name,flush=True)
    for seed in args.seeds:
        folder=args.version/'episodes'/args.split/f'seed_{seed}';folder.mkdir(parents=True)
        cfg=copy.deepcopy(config);cfg['seed']=seed
        (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        sim=Simulator(cfg);sim.paused=False
        (folder/'episode_parameters.json').write_text(json.dumps(sim.episode_parameters,indent=2)+'\n')
        recorder=DemonstrationRecorder(folder,renderer);before=time.perf_counter()
        try:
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
            recorder.close();write_telemetry(folder/'telemetry.csv',sim.telemetry)
        audit=audit_episode(folder)
        errors=np.array([np.linalg.norm(np.array(r['position_m'])-np.array(r['reference_horizon'][0][:3])) for r in sim.demonstrations])
        result=dict(status='passed',samples=len(errors),position_rms_m=float(np.sqrt(np.mean(errors**2))),position_max_m=float(errors.max()),wall_seconds=time.perf_counter()-before,audit=audit,
            source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for folder_name in ['control','figs','rendering','third_party'] for f in (ROOT/'Workflow/Simulation'/folder_name).rglob('*.py')})
        result['source_sha256'].update({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'Workflow/Learning').glob('*.py')})
        tail=[r['error_m'] for r in sim.telemetry if r['time_s']>=cfg['validation'].get('recovery_after_s',float('inf'))]
        result['max_error_after_recovery_m']=max(tail) if tail else None
        (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(seed=seed,**{k:result[k] for k in ['samples','position_rms_m','position_max_m','wall_seconds']})),flush=True)


if __name__=='__main__':main()

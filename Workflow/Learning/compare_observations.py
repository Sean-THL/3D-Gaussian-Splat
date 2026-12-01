#!/usr/bin/env python3
"""Compare visual and privileged-state students on matched validation flights."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

METHODS=[('bc_recovery_001','Visual · ordinary','#2979bf','--'),
         ('bc_full_state_001','Full state + RGB · ordinary','#119c87','-'),
         ('bc_recovery_balanced_001','Visual · recovery-balanced','#cf842e','--'),
         ('bc_full_state_balanced_001','Full state + RGB · recovery-balanced','#8b58a8','-')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((args.version/'version.json').read_text());seeds=record['splits']['validation']
    runs=[];reference_initials={};normalization=None
    for name,label,color,style in METHODS:
        train=args.version/'training'/name;folder=args.version/'evaluation'/f'{name}_validation'
        t=json.loads((train/'training_summary.json').read_text());e=json.loads((folder/'evaluation_summary.json').read_text())
        checkpoint_path=train/'best.pt'
        if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()!=e['checkpoint_sha256']:raise ValueError('Checkpoint identity mismatch')
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if checkpoint['dataset_index']['config_sha256']!=record['config_sha256'] or t['test_evaluated'] or e['split']!='validation':
            raise ValueError('Configuration/test isolation mismatch')
        norms=(checkpoint['action_mean'],checkpoint['action_std'])
        if normalization is None:normalization=norms
        if normalization!=norms:raise ValueError('Action scales differ between runs')
        if [r['seed'] for r in e['episodes']]!=seeds:raise ValueError('Validation seeds differ')
        trajectories=[]
        for episode in e['episodes']:
            if episode['physics_backend']!='dev_quad_motor_rk4' or episode['teacher_calls_during_rollout']!=0:
                raise ValueError('Different physics or expert fallback')
            rows=[json.loads(line) for line in (folder/f"seed_{episode['seed']}"/'trajectory.jsonl').read_text().splitlines()]
            initial={k:rows[0][k] for k in ('position_m','velocity_m_s','quaternion_xyzw','reference')}
            if episode['seed'] not in reference_initials:reference_initials[episode['seed']]=initial
            if initial!=reference_initials[episode['seed']]:raise ValueError('Initial state/reference differs')
            trajectories.append(rows)
        runs.append(dict(name=name,label=label,color=color,style=style,training=t,evaluation=e,trajectories=trajectories,
                         parameters=sum(value.numel() for value in checkpoint['model'].values())))
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    x=np.arange(len(seeds));width=.34
    for ax,pair,title in zip(axes,[(0,1),(2,3)],['Ordinary sampling','Recovery-balanced sampling']):
        for offset,index in zip([-.5,.5],pair):
            run=runs[index];episodes=run['evaluation']['episodes']
            bars=ax.bar(x+offset*width,[r['simulated_seconds'] for r in episodes],width,color=run['color'],label=run['label'].split(' · ')[0])
            for bar,episode in zip(bars,episodes):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.4,'OK' if episode['status']=='completed' else 'fail',ha='center',fontsize=8)
        target=[r['expected_decisions']*.05 for r in runs[pair[0]]['evaluation']['episodes']]
        ax.plot(x,target,'k_',markersize=22,label='Full-flight duration')
        ax.set(xticks=x,xticklabels=[str(seed) for seed in seeds],xlabel='Matched validation seed',ylabel='Simulated seconds before stop',title=title,ylim=(0,max(target)+4))
        ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Same expert demonstrations and analytical plant · extra state is diagnostic only',fontweight='bold')
    for ext in ('png','pdf'):fig.savefig(args.output/f'flight_completion.{ext}',dpi=170,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for i,(ax,seed) in enumerate(zip(axes.flat,seeds)):
        for run in runs:
            rows=run['trajectories'][i];episode=run['evaluation']['episodes'][i]
            times=[row['time_s'] for row in rows]+[episode['simulated_seconds']]
            errors=[100*row['error_m'] for row in rows]+[100*episode['terminal_error_m']]
            ax.plot(times,errors,color=run['color'],ls=run['style'],lw=1.7,label=run['label'])
        ax.axhline(30,color='#b34d4d',ls=':',label='30 cm stop threshold')
        ax.set(title=f'Seed {seed}',xlabel='Time (s)',ylabel='Individual-flight position error (cm)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Error magnitude per flight · no averaging or cancellation',fontweight='bold')
    for ext in ('png','pdf'):fig.savefig(args.output/f'tracking_errors.{ext}',dpi=170,facecolor='white')
    plt.close(fig)
    result=dict(validation_seeds=seeds,test_evaluated=False,physics_engine_changed=False,
        matched_checks='same initial p/v/quaternion/reference, action normalization, dataset config, analytical plant, no expert fallback',
        runs=[dict(name=r['name'],parameters=r['parameters'],observation_mode=r['training'].get('observation_mode','visual'),
            epochs=r['training']['epochs'],best_epoch=r['training']['best_epoch'],completed=r['evaluation']['completed'],
            total=r['evaluation']['total'],survived_seconds=[e['simulated_seconds'] for e in r['evaluation']['episodes']],
            validation_mse=r['training']['best_validation']['standardized_mse']) for r in runs],
        limitations=['Four previously used development validation seeds, not a final test benchmark.',
          'Full-state student retains RGB and appends physical state; it has 1,280 extra input weights.',
          'One training initialization per protocol; no statistical causal or sim2real claim.',
          'Failure-prefix RMS is not compared with completed-flight RMS.',
          'Full state includes simulator-only rotor/thrust signals, not a deployable sensor configuration.'])
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

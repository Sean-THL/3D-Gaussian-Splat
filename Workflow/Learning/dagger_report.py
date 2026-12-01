#!/usr/bin/env python3
"""Compare one completed visual DAgger pilot with its visual BC baseline."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--run',default='bc_dagger_001');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((args.version/'version.json').read_text());base=args.version/record['parent']
    candidates=[(base,'bc_recovery_balanced_001','Original visual BC','#2979bf'),(args.version,args.run,'Visual after DAgger round 1','#cf842e')]
    runs=[]
    for root,name,label,color in candidates:
        training=json.loads((root/'training'/name/'training_summary.json').read_text())
        evaluation=json.loads((root/'evaluation'/f'{name}_validation'/'evaluation_summary.json').read_text())
        history=json.loads((root/'training'/name/'history.json').read_text())
        if training['test_evaluated'] or evaluation['split']!='validation':raise ValueError('Expected validation-only comparison')
        runs.append(dict(root=root,name=name,label=label,color=color,training=training,evaluation=evaluation,history=history))
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(args.output/f'{name}.{ext}',dpi=170,facecolor='white')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for ax,run in zip(axes,runs):
        h=run['history'];x=[r['epoch'] for r in h]
        ax.semilogy(x,[r['train_mse'] for r in h],label='Training');ax.semilogy(x,[r['validation_balanced_mse'] for r in h],label='Validation')
        ax.axvline(run['training']['best_epoch'],color='#119c87',ls=':')
        ax.set(title=run['label'],xlabel='Epoch',ylabel='Balanced standardized action MSE (log)');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Action normalization was refitted after aggregation: raw scales are not a direct performance ranking',fontsize=11)
    save(fig,'loss')
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for ax,seed in zip(axes.flat,record['splits']['validation']):
        first=None
        for run in runs:
            episode=next(r for r in run['evaluation']['episodes'] if r['seed']==seed)
            rows=[json.loads(l) for l in (run['root']/'evaluation'/f"{run['name']}_validation"/f'seed_{seed}'/'trajectory.jsonl').read_text().splitlines()]
            initial=[rows[0][key] for key in ('position_m','velocity_m_s','quaternion_xyzw','reference')]
            if first is None:first=initial
            if initial!=first:raise ValueError('Unmatched initial state/reference')
            if episode['teacher_calls_during_rollout']!=0:raise ValueError('Validation used expert fallback')
            t=[r['time_s'] for r in rows]+[episode['simulated_seconds']]
            error=[100*r['error_m'] for r in rows]+[100*episode['terminal_error_m']]
            ax.plot(t,error,color=run['color'],label=run['label'])
        ax.axhline(30,color='#b34d4d',ls=':');ax.set(title=f'Seed {seed}',xlabel='Time (s)',ylabel='Position error (cm)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Student-only validation · no expert rescue; curves stop at the original 30 cm guard',fontsize=12)
    save(fig,'validation_errors')
    collection=[];counts=dict(student=0,expert_mixture=0,expert_safety=0)
    for stage in record['dagger_rounds']:
        for seed in stage['seeds']:
            folder=args.version/stage['folder']/f'seed_{seed}';s=json.loads((folder/'summary.json').read_text())
            rows=[json.loads(l) for l in (folder/'rgb_actions.jsonl').read_text().splitlines()]
            after=[r['dagger']['error_before_m'] for r in rows if r['time_s']>=5]
            collection.append(dict(seed=seed,samples=s['samples'],rollout_status=s['rollout_status'],executed_counts=s['executed_counts'],max_error_after_5s_m=max(after)))
            for key in counts:counts[key]+=s['executed_counts'][key]
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True);x=np.arange(len(collection));bottom=np.zeros(len(x))
    for key,color in [('student','#2979bf'),('expert_mixture','#cf842e'),('expert_safety','#b34d4d')]:
        values=np.array([r['executed_counts'][key] for r in collection]);ax.bar(x,values,bottom=bottom,label=key,color=color);bottom+=values
    ax.set(xticks=x,xticklabels=[r['seed'] for r in collection],xlabel='Training seed',ylabel='Applied control decisions',title='Mixture collection: every supervised target is NMPC, regardless of applied actor');ax.legend()
    save(fig,'action_sources')
    result=dict(collection=collection,total_new_samples=sum(r['samples'] for r in collection),executed_counts=counts,
        comparisons=[dict(run=r['name'],epochs=r['training']['epochs'],best_epoch=r['training']['best_epoch'],
            validation_completed=r['evaluation']['completed'],validation_total=r['evaluation']['total'],
            survived_seconds=[e['simulated_seconds'] for e in r['evaluation']['episodes']],
            physical_action_mae=r['training']['best_validation']['physical_mae']) for r in runs],
        notes=['First-round expert-probability 0.5 plus safety overrides; not a human-in-the-loop implementation.',
            'Only four existing training conditions, no new independent environment seeds; final tests unused.',
            'Mixture flight completion is not student-only success.',
            'Different action-normalization statistics mean standardized loss values across datasets are not directly comparable.',
            'No automatic additional rounds or reduced-beta schedule are implemented.'])
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

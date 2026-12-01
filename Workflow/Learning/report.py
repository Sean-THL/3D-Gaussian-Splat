#!/usr/bin/env python3
"""Plot actual training metrics and student-only test trajectories, including failures."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True);args=p.parse_args()
    history=json.loads((args.training/'history.json').read_text());training=json.loads((args.training/'training_summary.json').read_text());evaluation=json.loads((args.evaluation/'evaluation_summary.json').read_text());index=json.loads((args.version/'dataset_index.json').read_text())
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    rows=max(2,len(evaluation['episodes']))
    fig=plt.figure(figsize=(15,4.5*rows),constrained_layout=True);grid=fig.add_gridspec(rows,3)
    loss=fig.add_subplot(grid[0,0]);epochs=[r['epoch'] for r in history]
    balanced=training.get('balance_recovery',False)
    validation_key='validation_balanced_mse' if balanced else 'validation_mse'
    loss.plot(epochs,[r['train_mse'] for r in history],label='Training');loss.plot(epochs,[r[validation_key] for r in history],label='Validation')
    baseline=training['initial_validation']['balanced_mse'] if balanced else training['constant_action_baseline_validation_mse']
    loss.axhline(baseline,color='gray',ls=':',label='Constant-action validation baseline')
    loss.axvline(training['best_epoch'],color='#119c87',ls='--',alpha=.6)
    loss.set(title='Behavior-cloning loss',xlabel='Epoch',ylabel='Equal-group standardized MSE' if balanced else 'Standardized action MSE');loss.legend(fontsize=8);loss.grid(alpha=.2)
    note=fig.add_subplot(grid[1,0]);note.axis('off')
    counts={k:sum(r['samples'] for r in rows) for k,rows in index['splits'].items()}
    state_note=' + actual velocity/orientation/rates/motors/thrust' if training.get('observation_mode')=='full_state' else ''
    text=f"Closed-loop completed: {evaluation['completed']}/{evaluation['total']}\n\nTrain / validation / test samples:\n{counts['train']} / {counts['validation']} / {counts['test']}\n\nStudent inputs:\n3 RGB frames + position history\n+ future reference horizon\n{state_note}\n\nFull analytical motor plant\nNominal mass: 0.87 kg\nNMPC used for expert labels only\n\nNo teacher fallback during student tests\nNo Isaac or remote machine used"
    note.text(.03,.97,text,va='top',fontsize=11,color='#19334c')
    for i,episode in enumerate(evaluation['episodes']):
        seed=episode['seed'];folder=args.evaluation/f'seed_{seed}';student=[json.loads(l) for l in (folder/'trajectory.jsonl').read_text().splitlines()]
        teacher=[json.loads(l) for l in (args.version/'episodes'/evaluation.get('split','test')/f'seed_{seed}'/'rgb_actions.jsonl').read_text().splitlines()]
        pos=np.array([r['position_m'] for r in student]).reshape(-1,3);ref=np.array([r['reference_horizon'][0][:3] for r in teacher]);expert=np.array([r['position_m'] for r in teacher])
        ax=fig.add_subplot(grid[i,1]);ax.plot(ref[:,0],ref[:,1],'k--',lw=1.3,label='Reference');ax.plot(expert[:,0],expert[:,1],color='#119c87',lw=1,label='NMPC expert');ax.plot(pos[:,0],pos[:,1],color='#2979bf',label='Student')
        if len(pos):ax.scatter(*pos[-1,:2],marker='x',color='#c65b4f',zorder=5)
        ax.set(title=f"Seed {seed}: {episode['status']} ({episode['simulated_seconds']:.2f}s)",xlabel='World X (m)',ylabel='World Y (m)');ax.axis('equal');ax.legend(fontsize=8);ax.grid(alpha=.2)
        ax=fig.add_subplot(grid[i,2]);t=np.array([r['time_s'] for r in student]);error=np.array([r['error_m'] for r in student])
        expert_error=np.linalg.norm(expert-ref,axis=1);ax.plot([r['time_s'] for r in teacher],100*expert_error,color='#119c87',label='Expert full flight');ax.plot(t,100*error,color='#2979bf',label='Student recorded prefix')
        ax.axhline(30,color='#c65b4f',ls=':',label='Development stop threshold');ax.set(title='Actual closed-loop tracking error',xlabel='Time (s)',ylabel='3D error (cm)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    title='Privileged full-state diagnostic' if training.get('observation_mode')=='full_state' else 'Visual student'
    fig.suptitle(title+': analytical dynamics → expert labels → learning → student rollout',fontsize=16,fontweight='bold')
    for ext in ['png','pdf']:fig.savefig(args.evaluation/f'pipeline_results.{ext}',dpi=165,facecolor='white')
    plt.close(fig)
    print(args.evaluation/'pipeline_results.png')


if __name__=='__main__':main()

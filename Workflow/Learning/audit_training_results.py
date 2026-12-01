#!/usr/bin/env python3
"""Plot recorded optimization and closed-loop state errors; never rerun training."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

METHODS=[('bc_recovery_001','Visual · ordinary','#2979bf','--'),
         ('bc_recovery_balanced_001','Visual · recovery-balanced','#cf842e','--'),
         ('bc_full_state_001','Full state + RGB · ordinary','#119c87','-'),
         ('bc_full_state_balanced_001','Full state + RGB · recovery-balanced','#8b58a8','-')]


def state_errors(rows):
    time=np.array([r['time_s'] for r in rows]);ref=np.array([r['reference'] for r in rows])
    position=np.array([r['position_m'] for r in rows])-ref[:,:3]
    velocity=np.array([r['velocity_m_s'] for r in rows])-ref[:,3:6]
    yaw=Rotation.from_quat([r['quaternion_xyzw'] for r in rows]).as_euler('xyz')[:,2]
    yaw=np.arctan2(np.sin(yaw-ref[:,9]),np.cos(yaw-ref[:,9]))
    return time,position,velocity,np.rad2deg(yaw)


def rms_norm(values):return float(np.sqrt(np.mean(np.sum(values**2,axis=1))))


def save_figure(fig,output,name):
    for suffix in ('png','pdf','svg'):fig.savefig(output/f'{name}.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,
        'axes.spines.right':False,'font.size':10,'axes.titlesize':11,'legend.fontsize':8})
    sources={}
    def read(path):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    def read_rows(path):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest()
        return [json.loads(line) for line in raw.splitlines()]
    version=read(args.version/'version.json');seeds=version['splits']['validation']
    teacher={seed:read_rows(args.version/'episodes/validation'/f'seed_{seed}'/'rgb_actions.jsonl') for seed in seeds}
    runs=[];metrics=[];loss_metrics=[]
    for name,label,color,style in METHODS:
        training=read(args.version/'training'/name/'training_summary.json')
        history=read(args.version/'training'/name/'history.json')
        evaluation=read(args.version/'evaluation'/f'{name}_validation'/'evaluation_summary.json')
        if training['test_evaluated'] or evaluation['split']!='validation':raise ValueError('Expected validation-only experiments')
        if training['checkpoint_sha256']!=evaluation['checkpoint_sha256']:raise ValueError('Rollout checkpoint mismatch')
        balanced=training.get('balance_recovery','balanced' in name)
        criterion='balanced_mse' if balanced else 'standardized_mse'
        history_key='validation_balanced_mse' if balanced else 'validation_mse'
        best=next(row for row in history if row['epoch']==training['best_epoch'])
        np.testing.assert_allclose(best[history_key],training['best_validation'][criterion],rtol=1e-6)
        loss_metrics.append(dict(run=name,criterion=criterion,epochs=training['epochs'],best_epoch=training['best_epoch'],
            first_train_loss=history[0]['train_mse'],last_train_loss=history[-1]['train_mse'],
            first_validation_loss=history[0][history_key],best_validation_loss=training['best_validation'][criterion],
            last_validation_loss=history[-1][history_key],train_loss_at_best=best['train_mse']))
        trajectories={}
        for episode in evaluation['episodes']:
            seed=episode['seed'];rows=read_rows(args.version/'evaluation'/f'{name}_validation'/f'seed_{seed}'/'trajectory.jsonl')
            if not rows:raise ValueError('No state samples available')
            if episode['teacher_calls_during_rollout']!=0 or episode['physics_backend']!='dev_quad_motor_rk4':raise ValueError('Unexpected controller/physics')
            t,p_error,v_error,yaw_error=state_errors(rows)
            np.testing.assert_allclose(np.linalg.norm(p_error,axis=1),[r['error_m'] for r in rows],atol=1e-10)
            for index,row in enumerate(rows):
                target=teacher[seed][index]
                np.testing.assert_allclose(row['time_s'],target['time_s'],atol=1e-9)
                np.testing.assert_allclose(row['reference'],target['reference_horizon'][0],atol=1e-9)
            for field in ('position_m','velocity_m_s','quaternion_xyzw'):
                np.testing.assert_allclose(rows[0][field],teacher[seed][0][field],atol=1e-12)
            after=t>=5.;completed=episode['status']=='completed'
            result=dict(run=name,seed=seed,status=episode['status'],duration_s=episode['simulated_seconds'],
                rms_scope='full_flight' if completed else 'survived_prefix_only',position_rms_m=rms_norm(p_error),
                velocity_error_rms_m_s=rms_norm(v_error),yaw_error_rms_deg=float(np.sqrt(np.mean(yaw_error**2))),
                initial_position_error_m=float(np.linalg.norm(p_error[0])),terminal_error_m=episode['terminal_error_m'],
                bias_xyz_after_5s_m=p_error[after].mean(0).tolist() if after.any() else None,
                max_position_error_after_5s_m=float(np.linalg.norm(p_error[after],axis=1).max()) if after.any() else None,
                precision_5cm_after_5s=bool(np.linalg.norm(p_error[after],axis=1).max()<=.05) if completed and after.any() else None)
            np.testing.assert_allclose(result['position_rms_m'],episode['position_rms_m'],rtol=1e-10)
            metrics.append(result);trajectories[seed]=(rows,episode)
        runs.append(dict(name=name,label=label,color=color,style=style,training=training,history=history,
                         balanced=balanced,history_key=history_key,trajectories=trajectories,evaluation=evaluation))

    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,run in zip(axes.flat,runs):
        h=run['history'];epochs=[r['epoch'] for r in h];balanced=run['balanced']
        ax.semilogy(epochs,[r['train_mse'] for r in h],color='#2979bf',lw=1.8,label='Training (50/50 sampled)' if balanced else 'Training')
        ax.semilogy(epochs,[r[run['history_key']] for r in h],color='#d17a30',lw=1.8,label='Validation (equal group means)' if balanced else 'Validation')
        best_epoch=run['training']['best_epoch'];best=h[best_epoch-1]
        ax.axvline(best_epoch,color='#119c87',ls=':',lw=1.3)
        ax.scatter([best_epoch],[best[run['history_key']]],color='#119c87',zorder=5,label=f'Selected epoch {best_epoch}')
        ax.set(title=run['label'],xlabel='Epoch',ylabel='Equal-group action MSE (log)' if balanced else 'All-frame action MSE (log)')
        ax.grid(alpha=.2,which='both');ax.legend()
    fig.suptitle('Recorded training loss falls; validation plateaus or worsens',fontweight='bold',fontsize=15)
    fig.supxlabel('Standardized command errors, not position errors. Ordinary and balanced panels optimize different weightings.',fontsize=10)
    save_figure(fig,args.output,'loss_curves')

    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for ax,seed in zip(axes.flat,seeds):
        for run in runs:
            rows,episode=run['trajectories'][seed]
            t=[r['time_s'] for r in rows]+[episode['simulated_seconds']]
            error=[100*r['error_m'] for r in rows]+[100*episode['terminal_error_m']]
            ax.plot(t,error,color=run['color'],ls=run['style'],lw=1.7,label=run['label'])
        teach=teacher[seed];p=np.array([r['position_m'] for r in teach]);r=np.array([r['reference_horizon'][0][:3] for r in teach])
        ax.plot([r['time_s'] for r in teach],100*np.linalg.norm(p-r,axis=1),color='#333333',lw=1,label='NMPC expert')
        ax.axhline(30,color='#b34d4d',ls=':',lw=1.1,label='Original student stop limit')
        ax.axhline(5,color='#777777',ls=':',lw=.8,label='Additional precision reference')
        ax.axvspan(0,5,color='#dce6ed',alpha=.3)
        ax.set(title=f'Seed {seed}',xlabel='Simulation time (s)',ylabel='Position error magnitude (cm)');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
    fig.suptitle('Closed-loop tracking · separate flights, no mean-error cancellation',fontweight='bold',fontsize=14)
    save_figure(fig,args.output,'closed_loop_errors')

    full=runs[-1];chosen=[510002,510001]
    fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    colors=['#2979bf','#cf842e','#119c87']
    for col,seed in enumerate(chosen):
        rows,episode=full['trajectories'][seed];t,p_error,v_error,yaw_error=state_errors(rows)
        for axis,color in enumerate(colors):
            axes[0,col].plot(t,100*p_error[:,axis],color=color,label='XYZ'[axis],lw=1.5)
            axes[1,col].plot(t,v_error[:,axis],color=color,label='XYZ'[axis],lw=1.5)
        axes[2,col].plot(t,yaw_error,color='#8b58a8',lw=1.5,label='Wrapped yaw error')
        axes[0,col].set(title=f"Seed {seed} · position RMS {100*episode['position_rms_m']:.2f} cm",ylabel='Position error: actual − reference (cm)')
        axes[1,col].set(ylabel='Velocity error (m/s)')
        axes[2,col].set(ylabel='Yaw error (deg)',xlabel='Simulation time (s)')
        for ax in axes[:,col]:
            ax.axhline(0,color='#333333',lw=.8);ax.axvspan(0,5,color='#dce6ed',alpha=.3);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Full-state + recovery-balanced policy · representative low/high-error flights',fontweight='bold',fontsize=14)
    fig.supxlabel('Shaded first 5 s includes intentionally randomized starting errors. No roll/pitch or motor reference is asserted.',fontsize=10)
    save_figure(fig,args.output,'state_components')

    complete=[r for r in metrics if r['run']==METHODS[-1][0]]
    fig,ax=plt.subplots(figsize=(10,4.5),constrained_layout=True);x=np.arange(len(complete));width=.24
    for axis,color in enumerate(colors):
        ax.bar(x+(axis-1)*width,[100*r['bias_xyz_after_5s_m'][axis] for r in complete],width,color=color,label='XYZ'[axis])
    ax.axhline(0,color='#333333',lw=.8);ax.grid(axis='y',alpha=.2)
    ax.set(xticks=x,xticklabels=[r['seed'] for r in complete],xlabel='Validation seed',ylabel='Signed mean position error after 5 s (cm)',title='Offset varies by flight · full-state + recovery-balanced policy');ax.legend()
    save_figure(fig,args.output,'position_bias')

    with (args.output/'loss_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(loss_metrics[0]));writer.writeheader();writer.writerows(loss_metrics)
    with (args.output/'state_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    report=dict(dataset=str(args.version),human_in_loop_implemented=False,expert='NMPC only, static expert demonstrations',
        losses=loss_metrics,state_metrics=metrics,
        completed_full_state_precision_passes=sum(r['precision_5cm_after_5s'] for r in complete),
        precision_definition='Additional post-hoc quality diagnostic: recorded position error <= 5 cm for all t >= 5 s. Original completion guard remains 30 cm / 1.5 m/s.',
        notes=['No new training or rollouts; all curves use saved v3 results. The expanded v4 campaign has not been trained.',
          'Best-epoch checkpoints generated the evaluated flights, not the last-epoch checkpoints.',
          'Training/validation loss is standardized expert-command error, not physical position error.',
          'Failed-prefix RMS is not ranked against full-flight RMS.',
          'Initial position errors were intentionally randomized; all methods match their expert initial state/reference.',
          'Large drift diagnoses a closed-loop learned-policy pipeline limitation, not a unique neural-network root cause.',
          'No independent desired roll/pitch, motor-speed or achieved-thrust trajectories are stored; those tracking errors are not fabricated.'],
        source_sha256=sources)
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),completed_full_state_precision_passes=report['completed_full_state_precision_passes'],state_metrics=complete),indent=2))


if __name__=='__main__':main()

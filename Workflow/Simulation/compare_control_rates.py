#!/usr/bin/env python3
"""20 versus 50 Hz linear-MPC/geometric control on one full motor plant.

Common 1 s prediction duration and 200 Hz plant sampling. Stage costs scale with
dt, command-increment costs with 1/dt, and the extra terminal penalty is fixed.
Three runs per rate (alternating order) expose timing variability; trajectories
are deterministic repeats, not independent randomized robustness trials.
"""
import argparse,copy,hashlib,json,os,platform,sys,time
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from Workflow.Simulation.compare_motor_models import reference
from Workflow.Simulation.control.mpc_geometric import LinearMPCGeometric
from Workflow.Simulation.figs.motor_model import MotorQuadrotor
from Workflow.Simulation.figs.dynamics import State


def setup(base,hz):
    config=copy.deepcopy(base);config['control_hz']=hz
    scale=(1/hz)/.05;mpc=config['mpc'];mpc['horizon_steps']=hz
    for key in ['position_weight','velocity_weight','yaw_weight','input_weight']:mpc[key]*=scale
    mpc['input_change_weight']/=scale
    mpc['terminal_multiplier']=1+(base['mpc']['terminal_multiplier']-1)/scale
    return config


def simulate(config):
    dt=1/config['control_hz'];h=1/config['physics_hz'];substeps=round(dt/h)
    plant=MotorQuadrotor(config['vehicle'],config['vehicle'],config['geometric_controller'])
    controller=LinearMPCGeometric(config['mpc'],config['vehicle'],config['geometric_controller'],dt)
    state=plant.initialize_motor_state(State(np.array([0.,0.,1.2]),np.zeros(3),Rotation.identity(),np.zeros(3)))
    states=[];decisions=[];thrust=plant.mass*plant.gravity;rates=np.zeros(3)
    for k in range(1601):
        t=k*h
        if k<1600 and k%substeps==0:
            refs=np.array([reference(t+j*dt,config['task'],'a_to_b') for j in range(controller.horizon+1)])
            before=time.perf_counter();thrust,rates=controller.command_horizon(state,refs);elapsed=(time.perf_counter()-before)*1000
            decisions.append(dict(time_s=t,controller_ms=elapsed,solver=dict(controller.diagnostics),thrust_n=thrust,
                rates_rad_s=rates.tolist(),acceleration_m_s2=controller.acceleration_command.tolist()))
        angles=state.orientation.as_euler('xyz',degrees=True)
        states.append(dict(time_s=t,position_m=state.position.tolist(),velocity_m_s=state.velocity.tolist(),
            quaternion_xyzw=state.orientation.as_quat().tolist(),pitch_deg=float(angles[1]),reference=reference(t,config['task'],'a_to_b').tolist(),
            thrust_n=thrust,rates_rad_s=rates.tolist()))
        if k<1600:state=plant.step(state,thrust,rates,h)
    return dict(states=states,decisions=decisions)


def metrics(run,hz):
    states=run['states'];decisions=run['decisions'];t=np.array([r['time_s'] for r in states])
    p=np.array([r['position_m'] for r in states]);ref=np.array([r['reference'][:3] for r in states]);v=np.array([r['velocity_m_s'] for r in states]);error=np.linalg.norm(p-ref,axis=1)
    pitch=np.array([r['pitch_deg'] for r in states]);tail=t>=5
    valid=(error<=.005)&(np.linalg.norm(v,axis=1)<=.02)
    stays=np.logical_and.accumulate(valid[::-1])[::-1]
    candidates=t[tail&stays]
    timing=np.array([r['controller_ms'] for r in decisions]);rates=np.array([r['rates_rad_s'] for r in decisions]);thrust=np.array([r['thrust_n'] for r in decisions])
    return dict(position_rms_cm=float(np.sqrt(np.mean(error**2))*100),max_error_cm=float(error.max()*100),
        x_overshoot_after_arrival_cm=float(max(0.,p[tail,0].max()-3)*100),
        settling_after_arrival_s=None if not len(candidates) else float(candidates[0]-5),
        tail_pitch_peak_to_peak_deg=float(np.ptp(pitch[tail])),tail_error_rms_cm=float(np.sqrt(np.mean(error[tail]**2))*100),
        body_rate_slew_rms_rad_s2=float(np.sqrt(np.mean((np.diff(rates,axis=0)*hz)**2))),
        thrust_slew_rms_n_s=float(np.sqrt(np.mean((np.diff(thrust)*hz)**2))),
        controller_mean_ms=float(timing.mean()),controller_p95_ms=float(np.percentile(timing,95)),controller_max_ms=float(timing.max()),
        deadline_ms=1000/hz,deadline_misses=int((timing>1000/hz).sum()),decisions=len(decisions),failed_solves=sum(r['solver']['status']!='solved' for r in decisions))


def plot(runs,out):
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for hz,color in [(20,'#2979bf'),(50,'#119c87')]:
        run=runs[str(hz)];rows=run['states'];t=np.array([r['time_s'] for r in rows]);p=np.array([r['position_m'] for r in rows]);ref=np.array([r['reference'][:3] for r in rows]);tail=t>=5
        axes[0,0].plot(t,p[:,0],color=color,label=f'{hz} Hz')
        axes[0,1].plot(t,100*np.linalg.norm(p-ref,axis=1),color=color)
        axes[0,2].plot(t,[r['pitch_deg'] for r in rows],color=color)
        axes[1,0].plot(t[tail],100*(p[tail,0]-3),color=color,label=f'{hz} Hz')
        d=run['decisions'];td=[r['time_s'] for r in d]
        axes[1,1].plot(td,[r['rates_rad_s'][1] for r in d],color=color)
        axes[1,2].plot(td,[r['controller_ms'] for r in d],color=color,label=f'{hz} Hz')
    axes[0,0].plot(t,ref[:,0],'k--',lw=1,label='Reference');axes[0,0].legend()
    axes[1,0].axhline(0,color='#a6b0b9',ls='--',lw=1)
    axes[1,2].axhline(20,color='#119c87',ls='--',lw=1,label='50 Hz deadline');axes[1,2].axhline(50,color='#2979bf',ls=':',lw=1,label='20 Hz deadline');axes[1,2].legend(fontsize=8)
    for ax,y,title in zip(axes.flat,['World X (m)','3D position error (cm)','Pitch (degrees)','X minus endpoint (cm)','Body Y rate command (rad/s)','Complete controller call (ms)'],['Same A-to-B reference','Tracking error','Actual pitch','Endpoint overshoot and recovery','Command smoothness','Solve + preparation + conversion']):
        ax.set(xlabel='Time (s)',ylabel=y,title=title);ax.grid(alpha=.18)
    fig.suptitle('20 Hz vs 50 Hz · same full motor dynamics · same 1 s prediction horizon',fontsize=16,fontweight='bold')
    for ext in ['png','pdf']:fig.savefig(out/f'control_rate_comparison.{ext}',dpi=170)
    plt.close(fig)


def animate(runs,out):
    fig,axes=plt.subplots(2,1,figsize=(12,7));fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.86,hspace=.65)
    items=[]
    for ax,hz,color in zip(axes,[20,50],['#2979bf','#119c87']):
        ax.set(xlim=(-.6,3.8),ylim=(.65,1.85),aspect='equal',xlabel='World X (m)',ylabel='World Z (m)',title=f'{hz} Hz linear MPC + geometric conversion')
        ax.axhline(1.2,color='#ced6df',ls='--');ax.scatter([0,3],[1.2,1.2],marker='x',color='#19334c');ax.spines[['top','right']].set_visible(False)
        body,=ax.plot([],[],color=color,lw=4,marker='o',markersize=6);look,=ax.plot([],[],color=color,lw=1.5);info=ax.text(.02,.06,'',transform=ax.transAxes,color=color)
        items.append((body,look,info))
    fig.suptitle('Same A → B task · same full drone · 20 Hz versus 50 Hz control',fontsize=17,fontweight='bold')
    fig.text(.5,.025,'Actual simulated poses; schematic body and forward axis. No reconstructed-room or measured-camera claim.',ha='center',fontsize=9)
    writer=FFMpegWriter(fps=20,codec='libx264',bitrate=2200,extra_args=['-pix_fmt','yuv420p','-movflags','+faststart'])
    with writer.saving(fig,str(out/'control_rate_comparison.mp4'),dpi=100):
        for frame in range(161):
            for hz,(body,look,info) in zip([20,50],items):
                row=runs[str(hz)]['states'][frame*10];p=np.array(row['position_m']);r=Rotation.from_quat(row['quaternion_xyzw'])
                ends=np.array([p+r.apply([-.24,0,0]),p+r.apply([.24,0,0])]);body.set_data(ends[:,0],ends[:,2]);end=p+r.apply([.8,0,0]);look.set_data([p[0],end[0]],[p[2],end[2]])
                info.set_text(f"t={row['time_s']:.2f}s | x={p[0]:.3f}m | pitch={row['pitch_deg']:+.2f}°")
            writer.grab_frame(facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    base=json.loads((ROOT/'data/scene_20261025_200034/simulation/controller_comparison_20261112/config.json').read_text())
    configs={str(hz):setup(base,hz) for hz in [20,50]};runs={};trials={str(hz):[] for hz in [20,50]}
    (args.output/'configs.json').write_text(json.dumps(configs,indent=2)+'\n')
    for trial in range(3):
        for hz in ([20,50] if trial%2==0 else [50,20]):
            run=simulate(configs[str(hz)]);m=metrics(run,hz);trials[str(hz)].append(m)
            (args.output/f'{hz}hz_trial{trial+1}.json').write_text(json.dumps(run)+'\n')
            if trial==0:runs[str(hz)]=run
            print(trial+1,hz,json.dumps(m),flush=True)
    for hz,run in runs.items():
        assert len(run['states'])==1601
        np.testing.assert_array_equal([r['reference'] for r in run['states']],[r['reference'] for r in runs['20']['states']])
    sources=[Path(__file__).resolve(),ROOT/'Workflow/Simulation/control/mpc.py',ROOT/'Workflow/Simulation/control/mpc_geometric.py',ROOT/'Workflow/Simulation/figs/motor_model.py']
    report=dict(trials=trials,method=__doc__,timing_includes='reference horizon excluded; complete controller call includes preparation, solve and geometric conversion. Physics/rendering excluded; initialization excluded.',settling_definition='After reference arrival at t=5: 3D error <=5 mm AND speed <=0.02 m/s for every remaining 200 Hz sample until t=8.',cost_scaling=dict(stage='dt/0.05',increment='0.05/dt',terminal='Preserve extra terminal cost: multiplier=1+3/(dt/0.05)'),environment=dict(host=platform.node(),python=sys.version,openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),omp_threads=os.environ.get('OMP_NUM_THREADS')),checks='Same 200 Hz timestamps/reference and plant configuration; deterministic, level initial state; 1 s horizon at both rates.',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');plot(runs,args.output);animate(runs,args.output)


if __name__=='__main__':main()

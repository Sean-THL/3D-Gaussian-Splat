#!/usr/bin/env python3
"""Five paired starting-error trials: A=NMPC, B=linear MPC + geometric conversion.

Reference solid; per-controller mean tracking dashed. Both use the same full
motor dynamics. Reference is desired motion, not measured hardware truth.
Mean-position error and pooled trial error are reported separately.
"""
import argparse,copy,hashlib,json,os,platform,sys,time
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from Workflow.Simulation.compare_motor_models import reference
from Workflow.Simulation.compare_mpc_controllers import describe
from Workflow.Simulation.control.mpc_geometric import LinearMPCGeometric
from Workflow.Simulation.control.quadrotor_mpc import QuadrotorMPC
from Workflow.Simulation.figs.motor_model import MotorQuadrotor
from Workflow.Simulation.figs.dynamics import State
from Workflow.Simulation.third_party.dev_quad_control.quadrotor import desired_rotation

KINDS=['nonlinear_mpc','linear_mpc']
LABELS={'nonlinear_mpc':'A: NMPC','linear_mpc':'B: Linear MPC + geometric conversion'}
COLORS={'nonlinear_mpc':'#119c87','linear_mpc':'#2979bf'}


def starting_error(seed):
    rng=np.random.default_rng(seed)
    return dict(seed=seed,position_offset_m=rng.uniform(-.02,.02,3).tolist(),
        velocity_m_s=rng.uniform(-.02,.02,3).tolist(),rpy_error_deg=rng.uniform(-2.,2.,3).tolist())


def simulate(config,kind,scenario,start):
    nominal=copy.deepcopy(config['vehicle']);dt=1/config['control_hz'];h=1/config['physics_hz']
    plant=MotorQuadrotor(nominal,nominal,config['geometric_controller'])
    controller=(QuadrotorMPC(config['nmpc'],nominal,dt,h) if kind=='nonlinear_mpc'
        else LinearMPCGeometric(config['mpc'],nominal,config['geometric_controller'],dt))
    state=plant.initialize_motor_state(State(reference(0,config['task'],scenario)[:3]+start['position_offset_m'],
        np.array(start['velocity_m_s']),Rotation.from_euler('xyz',start['rpy_error_deg'],degrees=True),np.zeros(3)))
    total=32. if scenario=='figure8' else 8.;rows=[]
    for k in range(round(total/dt)+1):
        t=k*dt;refs=np.array([reference(t+j*dt,config['task'],scenario) for j in range(controller.horizon+1)])
        before=time.perf_counter();thrust,rates=controller.command_horizon(state,refs);elapsed=(time.perf_counter()-before)*1000
        row=dict(time_s=t,position_m=state.position.tolist(),velocity_m_s=state.velocity.tolist(),
            quaternion_xyzw=state.orientation.as_quat().tolist(),actual_body_rates_rad_s=state.body_rates.tolist(),
            motor_speeds_rad_s=state.motor_speeds_rad_s.tolist(),actual_thrust_n=state.actuator_thrust_n,
            reference=refs[0].tolist(),thrust_n=thrust,body_rate_command_rad_s=rates.tolist(),
            controller_time_ms=elapsed,solver=dict(controller.diagnostics),physics_time_ms=None,
            pitch_deg=float(state.orientation.as_euler('xyz',degrees=True)[1]))
        if k<round(total/dt):
            before=time.perf_counter()
            for _ in range(round(dt/h)):state=plant.step(state,thrust,rates,h)
            row['physics_time_ms']=(time.perf_counter()-before)*1000
        row['motor_saturation_steps']=plant.motor_saturation_steps;rows.append(row)
    return rows


def aggregate(trials,config,scenario):
    first=trials[KINDS[0]][0];ref=np.array([r['reference'] for r in first]);t=np.array([r['time_s'] for r in first])
    # A common ideal tilt reference for display, NOT measured attitude ground truth.
    # Roll/pitch are derived from reference acceleration + gravity, with no drag.
    rr=Rotation.from_matrix([desired_rotation(row[6:9]+[0,0,config['vehicle']['gravity_m_s2']],row[9]) for row in ref])
    reference_angles=np.rad2deg(np.unwrap(rr.as_euler('xyz'),axis=0))
    data={};metrics={}
    for kind in KINDS:
        for rows in trials[kind]:
            np.testing.assert_array_equal([r['reference'] for r in rows],ref)
            np.testing.assert_array_equal([r['time_s'] for r in rows],t)
        positions=np.array([[r['position_m'] for r in rows] for rows in trials[kind]])
        quaternions=np.array([[r['quaternion_xyzw'] for r in rows] for rows in trials[kind]])
        mean_rotation=Rotation.from_matrix([Rotation.from_quat(quaternions[:,i]).mean().as_matrix() for i in range(len(t))])
        mean_angles=np.rad2deg(np.unwrap(mean_rotation.as_euler('xyz'),axis=0))
        # Align trial Euler branches with their mean before plotting small-angle spread.
        trial_angles=np.array([np.rad2deg(np.unwrap(Rotation.from_quat(q).as_euler('xyz'),axis=0)) for q in quaternions])
        trial_angles+=360*np.round((mean_angles[None]-trial_angles)/360)
        mean_p=positions.mean(axis=0);error_mean=np.linalg.norm(mean_p-ref[:,:3],axis=1)
        errors=np.linalg.norm(positions-ref[None,:,:3],axis=2)
        timing=np.array([r['controller_time_ms'] for rows in trials[kind] for r in rows]);solver=np.array([r['solver']['solve_ms'] for rows in trials[kind] for r in rows])
        data[kind]=dict(mean_position_m=mean_p.tolist(),position_std_m=positions.std(axis=0).tolist(),
            trial_positions_m=positions.tolist(),mean_rpy_deg=mean_angles.tolist(),rpy_std_deg=trial_angles.std(axis=0).tolist(),
            error_of_mean_cm=(100*error_mean).tolist(),mean_trial_error_cm=(100*errors.mean(axis=0)).tolist())
        metrics[kind]=dict(trials=len(trials[kind]),pooled_position_rms_cm=float(np.sqrt(np.mean(errors**2))*100),
            mean_trajectory_rms_cm=float(np.sqrt(np.mean(error_mean**2))*100),
            mean_individual_trial_rms_cm=float(np.mean(np.sqrt(np.mean(errors**2,axis=1)))*100),
            maximum_individual_error_cm=float(errors.max()*100),controller_mean_ms=float(timing.mean()),
            controller_p95_ms=float(np.percentile(timing,95)),controller_max_ms=float(timing.max()),
            controller_over_50_ms=int((timing>50).sum()),solver_mean_ms=float(solver.mean()),
            failed_solves=sum(r['solver']['status']!='solved' for rows in trials[kind] for r in rows))
    return dict(scenario=scenario,time_s=t.tolist(),reference=ref.tolist(),reference_rpy_deg=reference_angles.tolist(),controllers=data,metrics=metrics)


def build_figure(data):
    t=np.array(data['time_s']);ref=np.array(data['reference']);ref_angles=np.array(data['reference_rpy_deg'])
    fig=plt.figure(figsize=(16,9),facecolor='white');grid=fig.add_gridspec(2,3,width_ratios=[1.3,1,1],left=.045,right=.97,bottom=.15,top=.82,wspace=.32,hspace=.40)
    path=fig.add_subplot(grid[:,0],projection='3d');roll=fig.add_subplot(grid[0,1]);pitch=fig.add_subplot(grid[1,1]);yaw=fig.add_subplot(grid[0,2]);error=fig.add_subplot(grid[1,2])
    fig.text(.045,.955,'Controller A vs B: mean tracking on the same full drone',fontsize=22,fontweight='bold',color='#19334c')
    scenario='Figure eight: 30 s + settling' if data['scenario']=='figure8' else 'A → B: 3 m over 4 s + holds'
    count=data['metrics'][KINDS[0]]['trials']
    fig.text(.045,.916,f'{scenario}  |  {count} paired starting-error trials per controller  |  20 Hz MPC, 200 Hz physics',fontsize=12,color='#667e91')
    handles=[Line2D([0],[0],color='#17212b',lw=2.5,label='Reference (solid)')]+[Line2D([0],[0],color=COLORS[k],ls='--',lw=2.2,label=LABELS[k]+' mean (dashed)') for k in KINDS]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.037,.895),ncol=3,frameon=False,fontsize=11)
    path.plot(*ref[:,:3].T,color='#17212b',lw=2.5)
    path.set(title='3D reference and mean trajectories',xlabel='World X (m)',ylabel='World Y (m)',zlabel='World Z (m)')
    path.view_init(elev=25,azim=-60)
    all_p=np.concatenate([ref[:,:3]]+[np.array(data['controllers'][k]['trial_positions_m']).reshape(-1,3) for k in KINDS])
    low=all_p.min(axis=0);high=all_p.max(axis=0);span=high-low
    for dimension,axis_set in enumerate([path.set_xlim,path.set_ylim,path.set_zlim]):
        margin=max(.02,span[dimension]*.12);axis_set(low[dimension]-margin,high[dimension]+margin)
    path.set_box_aspect([1,1,.65] if data['scenario']=='figure8' else [1,.25,.4])
    if data['scenario']=='a_to_b':
        path.set_yticks([-.02,0,.02]);path.set_zticks([1.18,1.20,1.22]);path.tick_params(labelsize=9)
    for axis in [path.xaxis,path.yaxis,path.zaxis]:axis.set_pane_color((1,1,1,1))
    angle_axes=[roll,pitch,yaw];artists={}
    for j,ax in enumerate(angle_axes):
        ax.plot(t,ref_angles[:,j],color='#17212b',lw=1.6)
        ax.set(title=['Roll versus time','Pitch versus time','Yaw versus time'][j],xlabel='Time (s)',ylabel='Angle (degrees)',xlim=(t[0],t[-1]))
    error.axhline(0,color='#17212b',lw=1.5);error.set(title='Distance from reference to each mean trajectory',xlabel='Time (s)',ylabel='3D error (cm)',xlim=(t[0],t[-1]))
    for kind in KINDS:
        d=data['controllers'][kind];color=COLORS[kind];mean=np.array(d['mean_position_m']);angles=np.array(d['mean_rpy_deg']);spread=np.array(d['rpy_std_deg'])
        for p in np.array(d['trial_positions_m']):path.plot(*p.T,color=color,alpha=.12,lw=.7)
        trail,=path.plot(*mean.T,color=color,ls='--',lw=2.2);marker,=path.plot([mean[0,0]],[mean[0,1]],[mean[0,2]],'o',color=color,ms=5)
        for j,ax in enumerate(angle_axes):
            ax.fill_between(t,angles[:,j]-spread[:,j],angles[:,j]+spread[:,j],color=color,alpha=.10)
            ax.plot(t,angles[:,j],color=color,ls='--',lw=1.8)
        error.plot(t,d['error_of_mean_cm'],color=color,ls='--',lw=1.8)
        error_marker,=error.plot([t[0]],[d['error_of_mean_cm'][0]],'o',color=color,ms=4)
        artists[kind]=(trail,marker,error_marker)
    cursors=[]
    for ax in [roll,pitch,yaw,error]:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);cursors.append(ax.axvline(t[0],color='#667e91',lw=1,alpha=.7))
    clock=fig.text(.965,.85,'',ha='right',fontsize=11,color='#19334c')
    fig.text(.045,.043,'Faint paths / shaded angles: trial variation. Roll/pitch reference is derived from acceleration + gravity; yaw is prescribed.',fontsize=10,color='#667e91')
    fig.text(.045,.020,'Reference is desired motion, not hardware ground truth. Error of the mean can hide cancellation; pooled per-trial errors are reported separately.',fontsize=10,color='#667e91')
    def update(index):
        for kind,(trail,marker,error_marker) in artists.items():
            mean=np.array(data['controllers'][kind]['mean_position_m']);part=mean[:index+1]
            trail.set_data_3d(part[:,0],part[:,1],part[:,2]);marker.set_data_3d([mean[index,0]],[mean[index,1]],[mean[index,2]])
            error_marker.set_data([t[index]],[data['controllers'][kind]['error_of_mean_cm'][index]])
        for cursor in cursors:cursor.set_xdata([t[index],t[index]])
        clock.set_text(f't = {t[index]:.2f} s')
    return fig,update


def export(data,destination,fps=10,render_video=True):
    fig,update=build_figure(data)
    # Static figure shows complete means; animated version progressively reveals them.
    for ext in ['png','pdf']:fig.savefig(destination/f"{data['scenario']}_mean_tracking.{ext}",dpi=160,facecolor='white')
    if render_video:
        writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=3500,extra_args=['-pix_fmt','yuv420p','-threads','2','-movflags','+faststart'])
        time_s=np.array(data['time_s']);video_t=np.arange(round(time_s[-1]*fps)+1)/fps
        with writer.saving(fig,str(destination/f"{data['scenario']}_mean_tracking.mp4"),dpi=80):
            for t in video_t:
                update(int(np.argmin(abs(time_s-t))));writer.grab_frame(facecolor='white')
                if round(t*fps)%(fps*4)==0:print(f"Rendering {data['scenario']}: {t:.1f}/{time_s[-1]:.1f}s",flush=True)
    plt.close(fig)
    # Separate XYZ plots make millimetre tracking differences visible without 3D perspective.
    t=np.array(data['time_s']);ref=np.array(data['reference']);fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,constrained_layout=True)
    for j,ax in enumerate(axes):
        ax.plot(t,ref[:,j],color='#17212b',lw=2,label='Reference')
        for kind in KINDS:
            d=data['controllers'][kind];mean=np.array(d['mean_position_m']);std=np.array(d['position_std_m']);color=COLORS[kind]
            ax.plot(t,mean[:,j],ls='--',color=color,lw=1.8,label=LABELS[kind]+' mean');ax.fill_between(t,mean[:,j]-std[:,j],mean[:,j]+std[:,j],color=color,alpha=.10)
        ax.set(ylabel=f'World {"XYZ"[j]} (m)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=9,ncol=3);axes[-1].set_xlabel('Time (s)');fig.suptitle('Solid reference, dashed mean tracking; shaded ±1 trial standard deviation',fontsize=14)
    fig.savefig(destination/f"{data['scenario']}_xyz_mean_tracking.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--trials',type=int,default=5);parser.add_argument('--plots-only',action='store_true');parser.add_argument('--render-only',action='store_true');args=parser.parse_args()
    if args.trials<2:parser.error('Use at least two trials for an ensemble mean.')
    if args.render_only:
        for scenario in ['figure8','a_to_b']:export(json.loads((args.output/f'{scenario}_means.json').read_text()),args.output)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'data/scene_20261025_200034/simulation/controller_comparison_20261112/config.json').read_text())
    starts=[starting_error(2026111301+i) for i in range(args.trials)]
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n');(args.output/'paired_starting_errors.json').write_text(json.dumps(starts,indent=2)+'\n')
    all_metrics={}
    for scenario in ['figure8','a_to_b']:
        trials={k:[] for k in KINDS}
        for i,start in enumerate(starts):
            pair={}
            for kind in (KINDS if i%2==0 else KINDS[::-1]):
                rows=simulate(config,kind,scenario,start);pair[kind]=rows;trials[kind].append(rows)
                (args.output/f'{scenario}_{kind}_trial{i+1}.json').write_text(json.dumps(rows)+'\n')
                print(scenario,i+1,LABELS[kind],json.dumps(describe(rows)),flush=True)
            for key in ['position_m','velocity_m_s','quaternion_xyzw','actual_body_rates_rad_s','motor_speeds_rad_s','actual_thrust_n']:
                np.testing.assert_array_equal(pair[KINDS[0]][0][key],pair[KINDS[1]][0][key])
        means=aggregate(trials,config,scenario);all_metrics[scenario]=means['metrics']
        (args.output/f'{scenario}_means.json').write_text(json.dumps(means,indent=2)+'\n')
    sources=[Path(__file__).resolve(),ROOT/'Workflow/Simulation/compare_mpc_controllers.py',ROOT/'Workflow/Simulation/compare_motor_models.py',ROOT/'Workflow/Simulation/control/mpc.py',ROOT/'Workflow/Simulation/control/quadrotor_mpc.py',ROOT/'Workflow/Simulation/control/mpc_geometric.py',ROOT/'Workflow/Simulation/figs/motor_model.py',ROOT/'Workflow/Simulation/third_party/dev_quad_control/quadrotor.py']
    report=dict(metrics=all_metrics,method=__doc__,trials=args.trials,seeds=[s['seed'] for s in starts],conditions='Only initial p/v/rpy vary; matched within each pair. Mass/motor parameters fixed and nominal. No noise, wind or appearance changes.',starting_ranges=dict(position_offset_m=[-.02,.02],velocity_m_s=[-.02,.02],roll_pitch_yaw_error_deg=[-2,2]),averaging='Arithmetic mean positions at identical timestamps; rotation-matrix mean orientation via scipy Rotation.mean, then Euler XYZ for display. Not an average between controllers.',error_definitions=dict(mean_trajectory='sqrt(mean_t ||mean_trial(p)-reference||^2)',pooled='sqrt(mean_trial,t ||p-reference||^2)'),timing='Entire controller command call excluding reference sampling, initialization, physics and visualization.',environment=dict(host=platform.node(),python=sys.version,openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),omp_threads=os.environ.get('OMP_NUM_THREADS')),source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if not args.plots_only:
        for scenario in ['figure8','a_to_b']:export(json.loads((args.output/f'{scenario}_means.json').read_text()),args.output)


if __name__=='__main__':main()

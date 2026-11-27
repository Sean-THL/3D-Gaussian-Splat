#!/usr/bin/env python3
"""Compare linear MPC + geometric conversion and NMPC on the SAME motor plant.

Raw measurements are saved before action application. Reference, initial full
state, actual motor parameters, rate loop, allocation, physics dt and final
command limits are paired. Controller costs/prediction models retain their
existing different formulations; this is not a tuning-optimality comparison.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from Workflow.Simulation.compare_motor_models import reference
from Workflow.Simulation.control.mpc_geometric import LinearMPCGeometric
from Workflow.Simulation.control.quadrotor_mpc import QuadrotorMPC
from Workflow.Simulation.figs.motor_model import MotorQuadrotor
from Workflow.Simulation.figs.dynamics import State

KINDS=['linear_mpc','nonlinear_mpc']
LABELS=['Linear MPC + geometric conversion','Nonlinear MPC → thrust/body rates']
COLORS=['#2979bf','#119c87']


def simulate(config,kind,scenario,mass_scale):
    nominal=copy.deepcopy(config['vehicle']);actual=copy.deepcopy(nominal)
    actual['mass_kg']*=mass_scale
    dt=1/config['control_hz'];h=1/config['physics_hz']
    plant=MotorQuadrotor(actual,nominal,config['geometric_controller'])
    controller=(LinearMPCGeometric(config['mpc'],nominal,config['geometric_controller'],dt)
        if kind=='linear_mpc' else QuadrotorMPC(config['nmpc'],nominal,dt,h))
    state=plant.initialize_motor_state(State(reference(0,config['task'],scenario)[:3],np.zeros(3),Rotation.identity(),np.zeros(3)))
    total=32. if scenario=='figure8' else 8.;rows=[]
    for k in range(round(total/dt)+1):
        t=k*dt;refs=np.array([reference(t+j*dt,config['task'],scenario) for j in range(controller.horizon+1)])
        before=time.perf_counter()
        thrust,rates=controller.command_horizon(state,refs)
        elapsed=1000*(time.perf_counter()-before)
        angles=state.orientation.as_euler('xyz',degrees=True)
        row=dict(time_s=t,position_m=state.position.tolist(),velocity_m_s=state.velocity.tolist(),
            quaternion_xyzw=state.orientation.as_quat().tolist(),actual_body_rates_rad_s=state.body_rates.tolist(),
            motor_speeds_rad_s=state.motor_speeds_rad_s.tolist(),actual_thrust_n=state.actuator_thrust_n,
            reference=refs[0].tolist(),thrust_n=thrust,body_rate_command_rad_s=rates.tolist(),
            roll_deg=float(angles[0]),pitch_deg=float(angles[1]),controller_time_ms=elapsed,
            solver=dict(controller.diagnostics),physics_time_ms=None)
        if k<round(total/dt):
            before=time.perf_counter()
            for _ in range(round(dt/h)):state=plant.step(state,thrust,rates,h)
            row['physics_time_ms']=1000*(time.perf_counter()-before)
        row['motor_saturation_steps']=plant.motor_saturation_steps
        rows.append(row)
    return rows


def describe(rows):
    p=np.array([r['position_m'] for r in rows]);v=np.array([r['velocity_m_s'] for r in rows]);ref=np.array([r['reference'] for r in rows])
    error=np.linalg.norm(p-ref[:,:3],axis=1);verror=np.linalg.norm(v-ref[:,3:6],axis=1)
    angles=Rotation.from_quat([r['quaternion_xyzw'] for r in rows]).as_euler('xyz')
    yaw_error=np.arctan2(np.sin(angles[:,2]-ref[:,9]),np.cos(angles[:,2]-ref[:,9]))
    timing=np.array([r['controller_time_ms'] for r in rows]);solver=np.array([r['solver']['solve_ms'] for r in rows])
    return dict(position_rms_cm=float(np.sqrt(np.mean(error**2))*100),position_max_cm=float(error.max()*100),
        velocity_rms_m_s=float(np.sqrt(np.mean(verror**2))),yaw_rms_deg=float(np.rad2deg(np.sqrt(np.mean(yaw_error**2)))),
        max_abs_pitch_deg=max(abs(r['pitch_deg']) for r in rows),controller_mean_ms=float(timing.mean()),
        controller_p95_ms=float(np.percentile(timing,95)),controller_max_ms=float(timing.max()),
        controller_over_50_ms=int((timing>50).sum()),solver_mean_ms=float(solver.mean()),
        physics_mean_ms=float(np.mean([r['physics_time_ms'] for r in rows if r['physics_time_ms'] is not None])),
        failed_solves=sum(r['solver']['status']!='solved' for r in rows),motor_saturation_steps=rows[-1]['motor_saturation_steps'])


def plots(case,out,title):
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for kind,label,color in zip(KINDS,LABELS,COLORS):
        rows=case[kind];t=np.array([r['time_s'] for r in rows]);p=np.array([r['position_m'] for r in rows]);ref=np.array([r['reference'] for r in rows])
        axes[0,0].plot(t,p[:,0],color=color,label=label)
        axes[0,1].plot(t,100*np.linalg.norm(p-ref[:,:3],axis=1),color=color)
        axes[0,2].plot(t,[r['pitch_deg'] for r in rows],color=color)
        axes[1,0].plot(t,[r['thrust_n'] for r in rows],color=color)
        axes[1,1].plot(t,np.array([r['body_rate_command_rad_s'] for r in rows])[:,1],color=color)
        axes[1,2].plot(t,[r['controller_time_ms'] for r in rows],color=color)
    axes[0,0].plot(t,ref[:,0],'k--',lw=1,label='Reference')
    axes[0,0].legend(fontsize=8)
    axes[1,2].axhline(50,color='#c25f51',ls='--',lw=1,label='20 Hz deadline');axes[1,2].legend(fontsize=8)
    for ax,y,title_ax in zip(axes.flat,['World X (m)','Position error (cm)','Pitch (degrees)','Thrust command (N)','Body Y rate command (rad/s)','Complete controller call (ms)'],['Actual position','Tracking error','Achieved attitude','Common training target','Common training target','Optimization + controller processing']):
        ax.set(xlabel='Time (s)',ylabel=y,title=title_ax);ax.grid(alpha=.18)
    fig.suptitle(title,fontsize=17,fontweight='bold')
    for extension in ['png','pdf']:fig.savefig(Path(str(out)+'.'+extension),dpi=170)
    plt.close(fig)


def animate_ab(case,out,fps):
    fig,axes=plt.subplots(2,1,figsize=(12,7))
    fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.86,hspace=.65)
    items=[]
    for ax,kind,label,color in zip(axes,KINDS,LABELS,COLORS):
        ax.set(xlim=(-.6,3.8),ylim=(.65,1.85),aspect='equal',xlabel='World X (m)',ylabel='World Z (m)',title=label)
        ax.axhline(1.2,color='#ced6df',ls='--');ax.scatter([0,3],[1.2,1.2],marker='x',color='#19334c')
        ax.spines[['top','right']].set_visible(False)
        trail,=ax.plot([],[],color=color,alpha=.3)
        body,=ax.plot([],[],color=color,lw=4,marker='o',markersize=6)
        look,=ax.plot([],[],color=color,lw=1.5)
        info=ax.text(.02,.06,'',transform=ax.transAxes,color=color)
        items.append((trail,body,look,info))
    fig.suptitle('Same A → B reference · same full motor dynamics',fontsize=18,fontweight='bold')
    fig.text(.5,.025,'Schematic body and forward axis from actual state; no rendered room or measured camera mount in this animation.',ha='center',fontsize=9)
    writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=2200,extra_args=['-pix_fmt','yuv420p','-movflags','+faststart'])
    with writer.saving(fig,str(out),dpi=100):
        for frame in range(8*fps+1):
            for kind,(trail,body,look,info) in zip(KINDS,items):
                rows=case[kind];index=min(round(frame/fps*20),len(rows)-1);row=rows[index]
                p=np.array(row['position_m']);r=Rotation.from_quat(row['quaternion_xyzw'])
                endpoints=np.array([p+r.apply([-.24,0,0]),p+r.apply([.24,0,0])])
                body.set_data(endpoints[:,0],endpoints[:,2]);past=np.array([q['position_m'] for q in rows[:index+1]])
                trail.set_data(past[:,0],past[:,2]);end=p+r.apply([.8,0,0]);look.set_data([p[0],end[0]],[p[2],end[2]])
                info.set_text(f"t={row['time_s']:.2f}s  |  x={p[0]:.2f}m  |  pitch={row['pitch_deg']:+.2f}°  |  controller={row['controller_time_ms']:.1f}ms")
            if frame==2*fps:fig.savefig(out.with_suffix('.png'),dpi=160)
            writer.grab_frame(facecolor='white')
    plt.close(fig)


def render_rgb(case,config,out,fps):
    from Workflow.Simulation.rendering.threedgut import GaussianRenderer
    renderer=GaussianRenderer({**config['rendering'],'width':640,'height':360},ROOT)
    (out.parent/'renderer_metadata.json').write_text(json.dumps(renderer.metadata,indent=2)+'\n')
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x470','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    try:
        for frame in range(32*fps+1):
            canvas=Image.new('RGB',(1280,470),'white');draw=ImageDraw.Draw(canvas);index=round(frame/fps*20)
            draw.text((15,10),'Same figure eight · same full motor dynamics · actual Gaussian RGB',font=font,fill='#19334c')
            for col,(kind,label,color) in enumerate(zip(KINDS,LABELS,COLORS)):
                row=case[kind][index];state=State(np.array(row['position_m']),np.array(row['velocity_m_s']),Rotation.from_quat(row['quaternion_xyzw']))
                rgb,_=renderer.render(state);canvas.paste(Image.fromarray(rgb),(640*col,70))
                error=np.linalg.norm(state.position-np.array(row['reference'][:3]))*100
                draw.text((640*col+12,42),label,font=font,fill=color)
                draw.text((640*col+12,440),f"t={row['time_s']:.1f}s | pitch={row['pitch_deg']:+.2f}° | error={error:.2f}cm",font=font,fill='#19334c')
            if frame==12*fps:canvas.save(out.with_suffix('.png'))
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError('Video encoding failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--render-video',action='store_true');parser.add_argument('--video-only',action='store_true')
    args=parser.parse_args()
    if args.video_only:
        config=json.loads((args.output/'config.json').read_text());case=json.loads((args.output/'figure8_nominal.json').read_text())
        render_rgb(case,config,args.output/'figure8_controller_comparison.mp4',5);return
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'Workflow/Simulation/configs/motor_mpc.json').read_text())
    # Equal final thrust/body-rate limits and the same nominal mass for both.
    vehicle=config['vehicle'];vehicle.update(max_thrust_to_weight=2.5,max_thrust_n=2.5*vehicle['mass_kg']*vehicle['gravity_m_s2'],
        rate_time_constant_s=.04,thrust_time_constant_s=.03,linear_drag_per_s=.15)
    config['task']['yaw_mode']='constant';config['randomization']['enabled']=False
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    summary={};cases={}
    for name,scenario,scale in [('figure8_nominal','figure8',1.),('a_to_b_nominal','a_to_b',1.),('figure8_heavier','figure8',1.15)]:
        case={kind:simulate(config,kind,scenario,scale) for kind in KINDS}
        np.testing.assert_array_equal([r['reference'] for r in case[KINDS[0]]],[r['reference'] for r in case[KINDS[1]]])
        for key in ['position_m','velocity_m_s','quaternion_xyzw','actual_body_rates_rad_s','motor_speeds_rad_s']:
            np.testing.assert_array_equal(case[KINDS[0]][0][key],case[KINDS[1]][0][key])
        summary[name]={kind:describe(rows) for kind,rows in case.items()};cases[name]=case
        (args.output/(name+'.json')).write_text(json.dumps(case)+'\n')
        plots(case,args.output/name,f'{scenario.replace("_"," ")} · identical full plant · actual mass ×{scale:g}')
        print(name,json.dumps(summary[name]),flush=True)
    sources=[Path(__file__).resolve(),ROOT/'Workflow/Simulation/compare_motor_models.py',ROOT/'Workflow/Simulation/control/mpc.py',ROOT/'Workflow/Simulation/control/mpc_geometric.py',ROOT/'Workflow/Simulation/control/quadrotor_mpc.py',ROOT/'Workflow/Simulation/figs/motor_model.py',ROOT/'Workflow/Simulation/third_party/dev_quad_control/quadrotor.py']
    report=dict(metrics=summary,method=__doc__,checks='Same reference arrays and initial full state verified for each pair. Same actual plant and final command bounds by construction.',limits=dict(thrust_n=[0,vehicle['max_thrust_n']],body_rate_rad_s=[-4,4]),timing='Controller call includes preparation + solve + geometric conversion where applicable; physics and rendering measured separately/excluded.',caveats=['Existing controller-specific costs retained, not jointly tuned','Linear MPC additionally has per-axis acceleration bounds','Only actual mass changes in heavier case; nominal controllers stay fixed','Nominal prediction models omit exact full motor dynamics','A-to-B is mechanical only, outside scene-coverage claims','Not a hardware or statistical robustness validation'],source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.output/'comparison_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    animate_ab(cases['a_to_b_nominal'],args.output/'a_to_b_controller_comparison.mp4',10)
    if args.render_video:render_rgb(cases['figure8_nominal'],config,args.output/'figure8_controller_comparison.mp4',5)


if __name__=='__main__':main()

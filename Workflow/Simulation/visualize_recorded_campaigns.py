#!/usr/bin/env python3
"""Read-only visualization of actual campaign_v1/v2 saved figure-eight episodes.

No simulator/controller/model rerun. Mean paths use linear interpolation of saved
world-frame states/references onto normalized elapsed route time t/T in [0,1].
Each campaign has its own mean recorded reference; campaigns are not paired tasks.
"""
import argparse,csv,hashlib,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from scipy.spatial.transform import Rotation
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Simulation.audit_dataset import audit_episode

NAMES=['campaign_v1','campaign_v2_motor_mpc']
LABELS=['Campaign 1 · Isaac PhysX / NMPC','Campaign 2 · Motor RK4 / linear MPC + geo']
COLORS=['#119c87','#2979bf']


def load_campaign(folder):
    episodes=[];grid=np.linspace(0,1,401)
    for path in sorted(folder.glob('pilot_test/runs/*/episode_*/rgb_actions.jsonl')):
        audit=audit_episode(path.parent);parameters=json.loads((path.parent/'episode_parameters.json').read_text());task=parameters['task']
        if task['trajectory_type']!='lissajous_figure8':continue
        rows=[json.loads(line) for line in path.read_text().splitlines()];t=np.array([r['time_s'] for r in rows]);duration=task['duration_s']
        assert np.all(np.diff(t)>0) and t[0]<=0 and t[-1]>=duration
        pos=np.array([r['position_m'] for r in rows]);refs=np.array([r['reference_horizon'][0] for r in rows]);reference=refs[:,:3]
        actual_angles=Rotation.from_quat([r['quaternion_xyzw'] for r in rows]).as_euler('xyz')
        refyaw=np.unwrap(refs[:,9]);actual_angles[:,2]=refyaw+np.arctan2(np.sin(actual_angles[:,2]-refyaw),np.cos(actual_angles[:,2]-refyaw))
        actual_angles=np.unwrap(actual_angles,axis=0)
        def align(a):
            return np.column_stack([np.interp(grid*duration,t,a[:,j]) for j in range(a.shape[1])])
        errors=np.linalg.norm(pos-reference,axis=1)
        episodes.append(dict(seed=parameters['seed'],folder=str(path.parent.relative_to(ROOT)),audit=audit,
            samples=len(rows),duration_s=duration,recorded_duration_s=float(t[-1]+rows[0]['horizon_dt_s']),
            task=task,pos=align(pos),ref=align(reference),angles_deg=np.rad2deg(align(actual_angles)),
            yaw_reference_deg=np.rad2deg(np.interp(grid*duration,t,refyaw)),
            error_cm=np.interp(grid*duration,t,errors)*100,
            rms_cm=float(np.sqrt(np.mean(errors**2))*100),max_cm=float(errors.max()*100),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            raw_times=t,raw_errors_cm=errors*100,raw_error_squared=errors**2,
            timing_ms=[r['solver']['solve_ms'] for r in rows],failed_solves=sum(r['solver']['status']!='solved' for r in rows)))
    if not episodes:raise ValueError('No recorded figure-eight episodes found: '+str(folder))
    # Use yaw branches consistent with the first episode before arithmetic means.
    for e in episodes:
        branch=360*round((episodes[0]['yaw_reference_deg'][0]-e['yaw_reference_deg'][0])/360)
        e['angles_deg'][:,2]+=branch;e['yaw_reference_deg']+=branch
    pos=np.array([e['pos'] for e in episodes]);ref=np.array([e['ref'] for e in episodes]);angles=np.array([e['angles_deg'] for e in episodes])
    meanpos=pos.mean(axis=0);meanref=ref.mean(axis=0)
    squared=np.concatenate([e['raw_error_squared'] for e in episodes]);timing=np.concatenate([e['timing_ms'] for e in episodes])
    result=dict(name=folder.name,phase=grid,episodes=episodes,mean_position=meanpos,mean_reference=meanref,
        mean_angles_deg=angles.mean(axis=0),std_angles_deg=angles.std(axis=0),mean_yaw_reference_deg=np.mean([e['yaw_reference_deg'] for e in episodes],axis=0),
        mean_path_error_cm=np.linalg.norm(meanpos-meanref,axis=1)*100,
        mean_individual_error_cm=np.mean([e['error_cm'] for e in episodes],axis=0),
        metrics=dict(episodes=len(episodes),samples=sum(e['samples'] for e in episodes),
            pooled_full_recording_rms_cm=float(np.sqrt(squared.mean())*100),maximum_recorded_error_cm=float(np.sqrt(squared.max())*100),
            mean_path_route_rms_cm=float(np.sqrt(np.mean(np.linalg.norm(meanpos-meanref,axis=1)**2))*100),
            solver_mean_ms=float(timing.mean()),solver_p95_ms=float(np.percentile(timing,95)),solver_max_ms=float(timing.max()),
            solver_over50_ms=int((timing>50).sum()),failed_solves=sum(e['failed_solves'] for e in episodes)))
    return result


def figure(data):
    fig=plt.figure(figsize=(20,10),facecolor='white')
    grid=fig.add_gridspec(2,5,width_ratios=[1.5,1,1,1,1.2],left=.035,right=.98,bottom=.15,top=.80,wspace=.43,hspace=.54)
    fig.text(.035,.955,'Actual recorded figure-eight campaigns',fontsize=25,fontweight='bold',color='#19334c')
    fig.text(.035,.916,'Saved RGB/action logs only · no simulation rerun · episodes aligned by normalized elapsed route time',fontsize=13,color='#667e91')
    fig.text(.035,.874,'Solid black: each campaign’s mean saved reference     Dashed color: its mean recorded tracking     Faint paths / bands: episode variation',fontsize=12)
    artists=[]
    for row,(campaign,label,color) in enumerate(zip(data,LABELS,COLORS)):
        phase=campaign['phase']*100;pos=campaign['mean_position'];ref=campaign['mean_reference'];angles=campaign['mean_angles_deg'];std=campaign['std_angles_deg']
        path=fig.add_subplot(grid[row,0],projection='3d');path.plot(*ref.T,color='#17212b',lw=2.3)
        for episode in campaign['episodes']:path.plot(*episode['pos'].T,color=color,alpha=.15,lw=.8)
        trail,=path.plot(*pos.T,ls='--',color=color,lw=2);marker,=path.plot([pos[0,0]],[pos[0,1]],[pos[0,2]],'o',color=color,ms=5)
        path.set(title=f"{label}\n{len(campaign['episodes'])} episodes / {campaign['metrics']['samples']:,} samples",xlabel='World X (m)',ylabel='World Y (m)',zlabel='World Z (m)')
        path.view_init(elev=24,azim=-60);path.set_box_aspect([1,1,.65])
        path.xaxis.set_major_locator(plt.MaxNLocator(3));path.yaxis.set_major_locator(plt.MaxNLocator(3));path.zaxis.set_major_locator(plt.MaxNLocator(3));path.tick_params(labelsize=8)
        full=np.concatenate([e['pos'] for e in campaign['episodes']]+[e['ref'] for e in campaign['episodes']])
        for j,setter in enumerate([path.set_xlim,path.set_ylim,path.set_zlim]):
            margin=max(.02,np.ptp(full[:,j])*.1);setter(full[:,j].min()-margin,full[:,j].max()+margin)
        for axis in [path.xaxis,path.yaxis,path.zaxis]:axis.set_pane_color((1,1,1,1))
        cursors=[]
        for j,title in enumerate(['Roll','Pitch','Yaw']):
            ax=fig.add_subplot(grid[row,j+1]);ax.fill_between(phase,angles[:,j]-std[:,j],angles[:,j]+std[:,j],color=color,alpha=.12);ax.plot(phase,angles[:,j],ls='--',color=color,lw=1.8)
            if j==2:ax.plot(phase,campaign['mean_yaw_reference_deg'],color='#17212b',lw=1.3)
            ax.set(title=title,xlabel='Elapsed route time (%)',ylabel='Angle (degrees)',xlim=(0,100));ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False);cursors.append(ax.axvline(0,color='#667e91',alpha=.6,lw=1))
        ax=fig.add_subplot(grid[row,4]);ax.axhline(0,color='#17212b',lw=1)
        ax.plot(phase,campaign['mean_individual_error_cm'],color=color,ls=':',lw=1.1,label='Mean episode distance')
        ax.plot(phase,campaign['mean_path_error_cm'],color=color,ls='--',lw=2,label='Distance of mean paths')
        point,=ax.plot([0],[campaign['mean_path_error_cm'][0]],'o',color=color,ms=4)
        ax.set(title='Reference-to-tracking error',xlabel='Elapsed route time (%)',ylabel='3D distance (cm)',xlim=(0,100));ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=7,frameon=False)
        cursors.append(ax.axvline(0,color='#667e91',alpha=.6,lw=1))
        durations=[e['duration_s'] for e in campaign['episodes']]
        clock=fig.text(.035,.515 if row==0 else .105,'',fontsize=10,color=color)
        artists.append((campaign,trail,marker,point,cursors,clock,min(durations),max(durations)))
    fig.text(.035,.061,'Routes differ in size, altitude, duration and yaw behavior. Raw world coordinates are retained; this is not an identical-task controller experiment.',fontsize=12,color='#667e91')
    fig.text(.035,.032,'Roll/pitch show recorded attitude only; solid yaw is saved reference yaw. No measured hardware ground truth. Means exclude the final settling hold.',fontsize=11,color='#667e91')
    def update(index):
        for campaign,trail,marker,point,cursors,clock,dmin,dmax in artists:
            pos=campaign['mean_position'];phase=campaign['phase'][index];part=pos[:index+1]
            trail.set_data_3d(part[:,0],part[:,1],part[:,2]);marker.set_data_3d([pos[index,0]],[pos[index,1]],[pos[index,2]])
            point.set_data([phase*100],[campaign['mean_path_error_cm'][index]])
            for cursor in cursors:cursor.set_xdata([phase*100,phase*100])
            clock.set_text(f'Route time {phase*100:.0f}% · recorded episode times {phase*dmin:.1f}–{phase*dmax:.1f} s')
    return fig,update


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--no-video',action='store_true');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    base=ROOT/'data/scene_20261025_200034/isaac_sim/campaigns';data=[load_campaign(base/name) for name in NAMES]
    fig,update=figure(data)
    for ext in ['png','pdf']:fig.savefig(args.output/f'actual_campaigns_figure8.{ext}',dpi=150,facecolor='white')
    if not args.no_video:
        writer=FFMpegWriter(fps=10,codec='libx264',bitrate=4000,extra_args=['-pix_fmt','yuv420p','-threads','2','-movflags','+faststart'])
        with writer.saving(fig,str(args.output/'actual_campaigns_figure8.mp4'),dpi=80):
            for frame in range(301):
                update(round(frame/300*400));writer.grab_frame(facecolor='white')
                if frame%50==0:print(f'Rendering actual campaign logs: {frame}/300 frames',flush=True)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
    for ax,campaign,label,color in zip(axes,data,LABELS,COLORS):
        for e in campaign['episodes']:ax.plot(e['raw_times'],e['raw_errors_cm'],label=f"Seed {e['seed']}",lw=1.2)
        ax.set(title=label,xlabel='Actual saved time (seconds)',ylabel='Reference tracking error (cm)');ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Individual recorded episode errors · original timestamps, including settling',fontsize=15,fontweight='bold');fig.savefig(args.output/'recorded_episode_errors_seconds.png',dpi=160);plt.close(fig)
    summary={};manifest=[]
    arrays={}
    for campaign in data:
        name=campaign['name'];summary[name]=campaign['metrics'];arrays[name]={key:campaign[key].tolist() for key in ['phase','mean_position','mean_reference','mean_angles_deg','std_angles_deg','mean_yaw_reference_deg','mean_path_error_cm','mean_individual_error_cm']}
        for e in campaign['episodes']:
            manifest.append({key:e[key] for key in ['seed','folder','samples','duration_s','recorded_duration_s','rms_cm','max_cm','source_sha256']}|dict(campaign=name,task=e['task'],audit=e['audit']))
    (args.output/'aligned_recorded_means.json').write_text(json.dumps(arrays,indent=2)+'\n')
    (args.output/'episode_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(metrics=summary,method=__doc__,alignment='Linear interpolation of saved positions, saved reference and unwrapped recorded Euler angles onto 401 samples t/T=0..1. No spatial normalization; each campaign keeps its mean saved reference.',error_note='Dashed error=norm(mean actual position - mean saved reference); dotted=mean of per-episode distances. Pooled RMS uses all original saved timestamps including final holds, not the mean paths.',caveats=['Campaign 1 and 2 are different experiments, not a controlled controller comparison','Campaign 1 varying width/height and velocity-aligned yaw; Campaign 2 fixed 0.6 m width/height and constant yaw with sampled offset','Normalized-time video is 30 s playback, not identical physical episode duration','Bands are episode standard deviation, not confidence intervals','Reference is desired trajectory, not measured hardware truth'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

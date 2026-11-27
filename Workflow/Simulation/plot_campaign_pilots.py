#!/usr/bin/env python3
"""Four-panel overview of recorded campaign pilots; never reruns simulation."""
import argparse,hashlib,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Simulation.audit_dataset import audit_episode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='Output filename stem')
    parser.add_argument('--title',required=True)
    args=parser.parse_args()
    folders=sorted(args.campaign.glob('pilot_test/runs/*/episode_*'))
    if not folders:parser.error('No recorded episodes found')
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    reports=[];all_errors=[]
    for folder in folders:
        audit=audit_episode(folder)
        path=folder/'rgb_actions.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines()]
        parameters=json.loads((folder/'episode_parameters.json').read_text())
        t=np.array([r['time_s'] for r in rows]);pos=np.array([r['position_m'] for r in rows]);ref=np.array([r['reference_horizon'][0][:3] for r in rows])
        angles=Rotation.from_quat([r['quaternion_xyzw'] for r in rows]).as_euler('xyz',degrees=True)
        errors=np.linalg.norm(pos-ref,axis=1);all_errors.extend(errors)
        label=f"Seed {parameters['seed']}"
        line,=axes[0,0].plot(pos[:,0],pos[:,1],label=label)
        axes[0,0].plot(ref[:,0],ref[:,1],'--',color=line.get_color(),alpha=.5)
        axes[0,1].plot(t,pos[:,2],label=label)
        axes[1,0].plot(t,100*errors,label=label)
        axes[1,1].plot(t,np.linalg.norm(angles[:,:2],axis=1),label=label)
        reports.append(dict(seed=parameters['seed'],folder=str(folder.resolve()),samples=len(rows),audit=audit,
            rms_error_cm=float(np.sqrt(np.mean(errors**2))*100),max_error_cm=float(errors.max()*100),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for ax,x,y,title in [(axes[0,0],'World X (m)','World Y (m)','Actual path (solid), reference (dashed)'),
        (axes[0,1],'Time (s)','World altitude (m)','Actual altitude'),
        (axes[1,0],'Time (s)','Error (cm)','Pre-action tracking error'),
        (axes[1,1],'Time (s)','Roll/pitch norm (degrees)','Actual attitude deviation')]:
        ax.set(xlabel=x,ylabel=y,title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].axis('equal');fig.suptitle(args.title,fontsize=16,fontweight='bold')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(Path(str(args.output)+'.'+ext),dpi=170,facecolor='white')
    plt.close(fig)
    error=np.array(all_errors)
    report=dict(title=args.title,episode_count=len(reports),sample_count=len(error),
        pooled_rms_cm=float(np.sqrt(np.mean(error**2))*100),max_error_cm=float(error.max()*100),episodes=reports,
        notes=['Original saved pre-action states and references only; no simulation rerun.',
            'Roll/pitch norm is sqrt(roll_deg^2 + pitch_deg^2), matching the Campaign 2 overview; it is not attitude-reference error.',
            'Episodes retain their recorded world coordinates and physical seconds; no averaging or phase alignment.'])
    Path(str(args.output)+'.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),episodes=len(reports),samples=len(error),rms_cm=report['pooled_rms_cm']),indent=2))


if __name__=='__main__':main()

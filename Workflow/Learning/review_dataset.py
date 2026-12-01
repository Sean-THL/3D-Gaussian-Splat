#!/usr/bin/env python3
"""Audit and visualize a collected local version, without training or test rollouts."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/dasc-matplotlib')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from Workflow.Learning.data import build_index


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',type=Path,required=True)
    p.add_argument('--partial',action='store_true',help='Review completed pilots; do not mark an incomplete campaign as audited')
    p.add_argument('--output',type=Path)
    args=p.parse_args();index=build_index(args.version,allow_incomplete=args.partial)
    if not index['splits']['train']:raise ValueError('No passed training episodes available to review')
    output=args.output or args.version/'review';output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    episodes=[]
    for i,entry in enumerate(index['splits']['train']):
        folder=args.version/entry['folder']
        rows=[json.loads(line) for line in (folder/'rgb_actions.jsonl').read_text().splitlines()]
        summary=json.loads((folder/'summary.json').read_text());parameters=json.loads((folder/'episode_parameters.json').read_text())
        pos=np.array([r['position_m'] for r in rows]);ref=np.array([r['reference_horizon'][0][:3] for r in rows])
        t=np.array([r['time_s'] for r in rows]);error=np.linalg.norm(pos-ref,axis=1)
        color=plt.cm.viridis(i/max(1,len(index['splits']['train'])-1))
        axes[0,0].plot(ref[:,0],ref[:,1],ls='--',color=color,alpha=.35,lw=.8)
        axes[0,0].plot(pos[:,0],pos[:,1],color=color,alpha=.8,lw=1.)
        axes[0,1].plot(t,pos[:,2],color=color,alpha=.8,lw=1.)
        axes[1,0].plot(t,100*error,color=color,alpha=.8,lw=1.)
        axes[1,1].plot(t,np.array([r['action_thrust_n'] for r in rows]),color=color,alpha=.8,lw=1.)
        episodes.append(dict(seed=entry['seed'],samples=len(rows),position_rms_m=summary['position_rms_m'],
                             position_max_m=summary['position_max_m'],initial=parameters['randomization']))
        if i<3:
            selected=[0,min(20,len(rows)-1),min(100,len(rows)-1),len(rows)//2,len(rows)-1]
            sheet=Image.new('RGB',(5*320,220),'white');draw=ImageDraw.Draw(sheet)
            for j,k in enumerate(selected):
                row=rows[k]
                with Image.open(folder/row['image']) as image:sheet.paste(image.resize((320,180)),(j*320,25))
                draw.text((j*320+8,7),f"Seed {entry['seed']} | t={row['time_s']:.2f}s",fill='#19334c')
            sheet.save(output/f"train_seed_{entry['seed']}_rgb.jpg",quality=95)
    axes[0,0].set(title='Training flights: actual solid / reference dashed',xlabel='World X (m)',ylabel='World Y (m)');axes[0,0].axis('equal')
    axes[0,1].set(title='Actual altitude',xlabel='Time (s)',ylabel='World Z (m)')
    axes[1,0].set(title='Individual-flight position error (no cancellation)',xlabel='Time (s)',ylabel='Error (cm)')
    axes[1,0].axvline(5,color='gray',ls=':',label='Recovery deadline');axes[1,0].legend()
    axes[1,1].set(title='Expert collective thrust',xlabel='Time (s)',ylabel='Thrust (N)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Local analytical NMPC recovery dataset · training episodes only',fontweight='bold',fontsize=15)
    for ext in ('png','pdf'):fig.savefig(output/f'dataset_overview.{ext}',dpi=160,facecolor='white')
    plt.close(fig)
    counts={split:dict(episodes=len(entries),samples=sum(e['samples'] for e in entries)) for split,entries in index['splits'].items()}
    summary=dict(status='audited' if index['collection_complete'] else 'partial_review',collection_complete=index['collection_complete'],missing_episodes=len(index['missing_episodes']),splits=counts,training_episodes=episodes,
                 note='Training views only. Structural audit does not establish policy success, scene fidelity or sim2real validity.')
    (output/'dataset_review.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(counts),flush=True)


if __name__=='__main__':main()

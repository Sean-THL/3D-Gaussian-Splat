#!/usr/bin/env python3
"""Campaign 2 RGB sheets from saved unaugmented, lossless PNG observations.

The two rows intentionally show the same decoded saved pixels: no distinct
augmented image exists in this campaign. No rerendering or dynamics are run.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dasc-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Simulation.audit_dataset import audit_episode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    episodes=[]
    for path in args.campaign.glob('pilot_test/runs/*/episode_*/rgb_actions.jsonl'):
        folder=path.parent;parameters=json.loads((folder/'episode_parameters.json').read_text());episodes.append((parameters['seed'],folder))
    episodes.sort();manifest=[];overview,overview_axes=plt.subplots(len(episodes),4,figsize=(16,2.7*len(episodes)),squeeze=False,facecolor='white')
    overview.subplots_adjust(left=.02,right=.99,bottom=.025,top=.96,hspace=.25,wspace=.025)
    for episode_index,(seed,folder) in enumerate(episodes):
        audit=audit_episode(folder);meta=json.loads((folder/'dataset_metadata.json').read_text())
        if meta.get('visual_randomization',{}).get('enabled',False):raise ValueError('This matching-row layout is only valid for unaugmented images')
        if meta['image_encoding']['format']!='png' or meta['image_encoding']['lossy']:raise ValueError('Expected original lossless PNGs')
        rows=[json.loads(line) for line in (folder/'rgb_actions.jsonl').read_text().splitlines()]
        indices=np.linspace(0,len(rows)-1,4).astype(int)
        fig,axes=plt.subplots(2,4,figsize=(16,6),facecolor='white')
        fig.subplots_adjust(left=.055,right=.99,bottom=.14,top=.84,hspace=.12,wspace=.025)
        fig.suptitle(f'Seed {seed} — clean synthetic RGB (top) / stored lossless PNG (bottom)',fontsize=16,fontweight='bold',color='#19334c',y=.965)
        fig.text(.5,.90,'Campaign 2 · appearance augmentation disabled · both rows use the same saved observations',ha='center',fontsize=11,color='#667e91')
        fig.text(.018,.67,'Clean RGB',rotation=90,va='center',fontsize=11,color='#19334c')
        fig.text(.018,.31,'Stored PNG',rotation=90,va='center',fontsize=11,color='#19334c')
        frames=[]
        for col,index in enumerate(indices):
            row=rows[index];image_path=folder/row['image'];digest=hashlib.sha256(image_path.read_bytes()).hexdigest();assert digest==row['image_sha256']
            with Image.open(image_path) as image:rgb=np.asarray(image.convert('RGB')).copy()
            for r in range(2):axes[r,col].imshow(rgb);axes[r,col].axis('off')
            pos=row['position_m'];caption=f"t={row['time_s']:.2f} s  |  XYZ=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f}) m"
            axes[0,col].set_title(caption,fontsize=9,color='#19334c',pad=7)
            ax=overview_axes[episode_index,col];ax.imshow(rgb);ax.axis('off');ax.set_title(f"Seed {seed} · t={row['time_s']:.2f}s",fontsize=10,color='#19334c')
            frames.append(dict(index=int(index),time_s=row['time_s'],position_m=pos,image=str(image_path.resolve()),image_sha256=digest))
        fig.text(.055,.07,'Same saved pose and same pixels in each column. PNG is lossless; no appearance augmentation was applied.',fontsize=10,color='#667e91')
        fig.text(.055,.035,'Both rows are synthetic 3DGS RGB. Neither is real camera RGB, and this is not a matched-real fidelity test.',fontsize=10,color='#667e91')
        for ext in ['png','pdf']:fig.savefig(args.output/f'seed_{seed}_clean_vs_stored.{ext}',dpi=160,facecolor='white')
        plt.close(fig)
        manifest.append(dict(seed=seed,episode=str(folder.resolve()),audit=audit,encoding=meta['image_encoding'],visual_randomization=meta['visual_randomization'],frames=frames))
    overview.suptitle('Campaign 2 · original unaugmented RGB · four saved timestamps per episode',fontsize=17,fontweight='bold',color='#19334c',y=.99)
    for ext in ['png','pdf']:overview.savefig(args.output/f'all_seeds_stored_rgb.{ext}',dpi=150,facecolor='white')
    plt.close(overview)
    (args.output/'rgb_sheet_manifest.json').write_text(json.dumps(dict(method=__doc__,episodes=manifest),indent=2)+'\n')
    (args.output/'README.md').write_text('''# Campaign 2 RGB review sheets

These use only the original stored RGB observations from all six Campaign 2
episodes. No model rerender or dynamics rerun was performed. Four evenly spaced
saved frame indices are selected per episode, including the first and last.

`seed_*_clean_vs_stored.png/.pdf` match Campaign 1's two-row presentation style.
However, Campaign 2 had appearance augmentation disabled and stored lossless
PNG. Therefore both rows intentionally show identical decoded saved pixels.
There is no augmented-JPEG comparison in these data; the top row is the stored
clean observation, not a separately preserved pre-encoding tensor or new render.
Neither row is recorded real-camera RGB.

`all_seeds_stored_rgb.png/.pdf` provide a nonduplicated 6 × 4 overview.
`rgb_sheet_manifest.json` records every selected source path, timestamp, pose,
checksum, storage metadata and dataset audit. All selected image checksums
were checked against their saved RGB/action row. Source files were unchanged.
''')
    print(json.dumps(dict(output=str(args.output),episodes=len(manifest),selected_images=sum(len(e['frames']) for e in manifest),top_bottom_pixels='identical; augmentation disabled, lossless PNG'),indent=2))


if __name__=='__main__':main()

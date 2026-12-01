#!/usr/bin/env python3
"""Behavior-cloning baseline with episode-disjoint splits and train-only stats."""
import argparse,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Learning.data import EpisodeDataset,build_index
from Workflow.Learning.policy import VisualPolicy
from Workflow.Learning.observations import HISTORY,observation_spec


def save_checkpoint(checkpoint,path):
    # Interrupted writes must not destroy the previous usable checkpoint.
    temporary=path.with_suffix(path.suffix+'.tmp')
    try:
        torch.save(checkpoint,temporary)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_test_split(version,index,batch_size,validate,skip_test,observation_mode='visual',image_cache_size=256):
    if skip_test:
        return None,None,None
    test=EpisodeDataset(version,index,'test',observation_mode,image_cache_size=image_cache_size)
    loader=DataLoader(test,batch_size=batch_size,shuffle=False,num_workers=0)
    return len(test),validate(loader),validate(loader,zero_images=True)


def recovery_mask(dataset,rate_limit):
    # Labels control sampling/metrics only; they are never student inputs.
    rates=np.linalg.norm(dataset.actions[:,1:]*rate_limit,axis=1)
    error=np.linalg.norm(dataset.features[:,HISTORY*3:HISTORY*3+3],axis=1)
    return (rates>.15)|(error>.025)


def recovery_weights(mask):
    count=int(np.count_nonzero(mask))
    if count==0 or count==len(mask):raise ValueError('Balanced sampling requires recovery and nominal examples')
    return np.where(mask,.5/count,.5/(len(mask)-count))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch-size',type=int,default=96);p.add_argument('--seed',type=int,default=777);p.add_argument('--skip-test',action='store_true',help='Development run: do not load or predict test examples');p.add_argument('--balance-recovery',action='store_true',help='Sample recovery/nominal groups equally; select by balanced validation MSE');p.add_argument('--observation-mode',choices=['visual','full_state'],default='visual',help='Full state is a privileged diagnostic, not the deployable visual policy');p.add_argument('--image-cache-size',type=int,default=256,help='Maximum decoded images per split; 256 keeps large datasets memory-bounded');args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.image_cache_size<0:raise ValueError('Positive epoch and batch-size counts required')
    args.output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
    index=build_index(args.version)
    spec=observation_spec(args.observation_mode)
    train=EpisodeDataset(args.version,index,'train',args.observation_mode,image_cache_size=args.image_cache_size);validation=EpisodeDataset(args.version,index,'validation',args.observation_mode,image_cache_size=args.image_cache_size)
    config=json.loads((args.version/'config.json').read_text());vehicle=config['vehicle']
    feature_mean=train.features.mean(axis=0);feature_std=np.maximum(train.features.std(axis=0),.05)
    action_mean=train.actions.mean(axis=0);action_std=np.maximum(train.actions.std(axis=0),1e-4)
    fm=torch.tensor(feature_mean,device=device);fs=torch.tensor(feature_std,device=device)
    am=torch.tensor(action_mean,device=device);astd=torch.tensor(action_std,device=device)
    generator=torch.Generator().manual_seed(args.seed)
    train_mask=recovery_mask(train,vehicle['max_body_rate_rad_s'])
    sampler=WeightedRandomSampler(torch.tensor(recovery_weights(train_mask)),len(train),replacement=True,generator=generator) if args.balance_recovery else None
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=sampler is None,sampler=sampler,generator=generator,num_workers=0)
    val_loader=DataLoader(validation,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=VisualPolicy(spec['feature_size']).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3)
    def validate(loader,zero_images=False):
        model.eval();squared=[];physical=[];target=[]
        with torch.no_grad():
            for images,features,actions in loader:
                images=images.to(device).float()/127.5-1
                if zero_images:images.zero_()
                features=(features.to(device)-fm)/fs;actions=actions.to(device)
                pred=model(images,features);norm=pred*astd+am
                squared.append(((pred-(actions-am)/astd)**2).cpu().numpy())
                physical.append(norm.cpu().numpy());target.append(actions.cpu().numpy())
        pred=np.concatenate(physical);truth=np.concatenate(target)
        per_sample=np.concatenate(squared).mean(axis=1);mask=recovery_mask(loader.dataset,vehicle['max_body_rate_rad_s'])
        group_metrics=dict(recovery_mse=float(per_sample[mask].mean()) if mask.any() else None,nominal_mse=float(per_sample[~mask].mean()) if (~mask).any() else None)
        balanced=float(np.mean([value for value in group_metrics.values() if value is not None]))
        units=np.array([vehicle['mass_kg']*vehicle['gravity_m_s2']]+[vehicle['max_body_rate_rad_s']]*3)
        return dict(**group_metrics,balanced_mse=balanced,standardized_mse=float(np.concatenate(squared).mean()),physical_mae=(np.abs(pred-truth)*units).mean(axis=0).tolist(),normalized_mse=float(np.mean((pred-truth)**2)))
    baseline_val=float(np.mean(((validation.actions-action_mean)/action_std)**2))
    selection_key='balanced_mse' if args.balance_recovery else 'standardized_mse'
    history=[];best=float('inf');best_epoch=0;started=time.perf_counter();stale=0
    initial=validate(val_loader)
    print(json.dumps(dict(device=str(device),train_samples=len(train),validation_samples=len(validation),parameters=sum(p.numel() for p in model.parameters()),initial_validation=initial,constant_action_baseline_mse=baseline_val)),flush=True)
    metadata=dict(image_cache_size=args.image_cache_size,balance_recovery=args.balance_recovery,recovery_rule='body-rate norm > 0.15 rad/s OR position error > 0.025 m',observation_mode=args.observation_mode,observation_spec=spec,feature_mean=feature_mean.tolist(),feature_std=feature_std.tolist(),action_mean=action_mean.tolist(),action_std=action_std.tolist(),vehicle=vehicle,config=config,dataset_index=index,seed=args.seed,
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'Workflow/Learning').glob('*.py')})
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.;sample_count=0
        for images,features,actions in train_loader:
            images=images.to(device).float()/127.5-1;features=(features.to(device)-fm)/fs;target=(actions.to(device)-am)/astd
            pred=model(images,features);loss=nn.functional.mse_loss(pred,target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();loss_sum+=float(loss.detach().cpu())*len(images);sample_count+=len(images)
        val=validate(val_loader);scheduler.step(val[selection_key])
        row=dict(epoch=epoch,train_mse=loss_sum/sample_count,validation_mse=val['standardized_mse'],validation_balanced_mse=val['balanced_mse'],selection_mse=val[selection_key],learning_rate=optimizer.param_groups[0]['lr']);history.append(row)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        checkpoint=dict(**metadata,model=state,epoch=epoch,validation=val)
        save_checkpoint(checkpoint,args.output/'last.pt')
        if val[selection_key]<best:
            best=val[selection_key];best_epoch=epoch;stale=0;save_checkpoint(checkpoint,args.output/'best.pt')
        else:stale+=1
        (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        if stale>=8:break
    best_checkpoint=torch.load(args.output/'best.pt',map_location=device,weights_only=False);model.load_state_dict(best_checkpoint['model'])
    val=validate(val_loader)
    # Test split is loaded only after model selection is complete.
    test_samples,test_result,test_without_rgb=evaluate_test_split(args.version,index,args.batch_size,validate,args.skip_test,args.observation_mode,args.image_cache_size)
    summary=dict(status='training_completed_closed_loop_evaluation_required',device=str(device),epochs=len(history),best_epoch=best_epoch,
        observation_mode=args.observation_mode,diagnostic_only=args.observation_mode=='full_state',balance_recovery=args.balance_recovery,recovery_train_samples=int(train_mask.sum()),checkpoint_selection_metric=selection_key,train_samples=len(train),validation_samples=len(validation),test_samples=test_samples,test_evaluated=not args.skip_test,initial_validation=initial,best_validation=val,
        constant_action_baseline_validation_mse=baseline_val,test=test_result,test_zero_rgb_ablation=test_without_rgb,
        physical_mae_units=['thrust N','body X rate rad/s','body Y rate rad/s','body Z rate rad/s'],
        wall_seconds=time.perf_counter()-started,checkpoint_sha256=hashlib.sha256((args.output/'best.pt').read_bytes()).hexdigest(),
        limitations=['Small development dataset; frame counts do not establish independent scene diversity.','Offline loss is not closed-loop tracking performance.','Privileged full-state diagnostic; not a deployable visual policy.' if args.observation_mode=='full_state' else 'Student inputs exclude true velocity/attitude/body rates/motor state; image and position histories must provide temporal information.'])
    (args.output/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

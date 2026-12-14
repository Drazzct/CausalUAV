"""Train the foreground/quality and raw-logit class calibrators in one flow."""
import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from region_common import digest,save_json
from uncertainty_features import NAMES,partition,extract,targets,read_ignore
from uncertainty_calibrator import Calibrator,objective
from class_logit_calibration import LOGIT_NAMES,ClassCalibrator,class_features


def fit_one(kind,x,ys,t,ts,config,path,source_sha,writer,stream):
    mean=x.mean(0);scale=x.std(0).clamp(min=.05);z=(x-mean)/scale;zt=(t-mean)/scale
    torch.manual_seed(config['seed'])
    model=Calibrator(len(NAMES)) if kind=='foreground_quality' else ClassCalibrator()
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr0'],weight_decay=config['weight_decay'])
    best=math.inf;epochs=config['epochs']
    def loss_for(output,labels):
        return objective(output,*labels)[0] if kind=='foreground_quality' else F.cross_entropy(output,labels[0])
    for epoch in range(epochs):
        model.train();total=0.;count=0
        for ids in torch.randperm(len(x)).split(config['batch']):
            optimizer.zero_grad(set_to_none=True);loss=loss_for(model(z[ids]),[y[ids] for y in ys])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite calibration loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite calibration gradient')
            optimizer.step();total+=float(loss.detach())*len(ids);count+=len(ids)
        model.eval();value=0.
        with torch.no_grad():
            for i in range(0,len(t),8192):
                n=len(t[i:i+8192]);value+=float(loss_for(model(zt[i:i+8192]),[y[i:i+8192] for y in ts]))*n
        value/=len(t)
        row=dict(kind=kind,epoch=epoch+1,fit_loss=total/count,tune_loss=value)
        writer.writerow(row);stream.flush();print('PIPELINE FIT',row,flush=True)
        if value<best:
            best=value;torch.save(dict(state_dict=model.state_dict(),mean=mean,scale=scale,epoch=epoch+1,
                dimensions=x.shape[1],features=NAMES if kind=='foreground_quality' else LOGIT_NAMES,
                source_sha256=source_sha,kind=kind),path)
        for group in optimizer.param_groups:
            group['lr']=config['lr0']*(config['lrf']+(1-config['lrf'])*(1+math.cos(math.pi*(epoch+1)/epochs))/2)
    return dict(path=str(path.resolve()),sha256=digest(path),best_train_holdout_loss=best)


def fit_calibrators(records,config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    xs=[];raw_xs=[];fgs=[];classes=[];qualities=[];valids=[];fits=[];counts=dict(fit_images=0,tune_images=0)
    for i,r in enumerate(records,1):
        if '/VisDrone2019-DET-train/images/' not in r['image']:raise RuntimeError('Calibration must use TRAIN')
        x,_,_=extract(r['candidates'],len(r['full']),r['shape'],config['feature_recipe'])
        fg,cls,q,valid=targets(r['candidates'],r['gt_boxes'],r['gt_classes'],read_ignore(r['image']))
        is_fit=partition(r['image'])=='fit';counts['fit_images' if is_fit else 'tune_images']+=1
        xs.append(x);raw_xs.append(class_features(x,r['candidate_logits'],True));fgs.append(fg);classes.append(cls);qualities.append(q)
        valids.append(valid);fits.append(np.full(len(x),is_fit))
        if i%500==0:print('PIPELINE FIT FEATURES',i,'/6471',flush=True)
    if (counts['fit_images'],counts['tune_images'])!=(4373,2098):raise RuntimeError('Invalid train group split')
    x=torch.from_numpy(np.concatenate(xs));raw_x=torch.from_numpy(np.concatenate(raw_xs))
    fg=torch.from_numpy(np.concatenate(fgs));cls=torch.from_numpy(np.concatenate(classes)).long();q=torch.from_numpy(np.concatenate(qualities))
    valid=torch.from_numpy(np.concatenate(valids));fit=torch.from_numpy(np.concatenate(fits));positive=fg>.5
    fit_ids=torch.where(fit&valid)[0];tune_ids=torch.where(~fit&valid)[0]
    fit_pos=torch.where(fit&valid&positive)[0];tune_pos=torch.where(~fit&valid&positive)[0]
    if len(fit_ids)<10000 or len(tune_ids)<1000:raise RuntimeError('Insufficient calibration data')
    counts.update(fit_valid=len(fit_ids),tune_valid=len(tune_ids),fit_foreground=len(fit_pos),tune_foreground=len(tune_pos))
    save_json(out/'split.json',counts)
    torch.set_num_threads(4)
    with (out/'history.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['kind','epoch','fit_loss','tune_loss'],lineterminator='\n');writer.writeheader()
        fg_model=fit_one('foreground_quality',x[fit_ids],[fg[fit_ids],cls[fit_ids],q[fit_ids]],
            x[tune_ids],[fg[tune_ids],cls[tune_ids],q[tune_ids]],config['calibration'],out/'foreground_quality.pt',config['detector']['sha256'],writer,stream)
        cls_model=fit_one('class_logits',raw_x[fit_pos],[cls[fit_pos]],raw_x[tune_pos],[cls[tune_pos]],
            config['calibration'],out/'class_logits.pt',config['detector']['sha256'],writer,stream)
    torch.set_num_threads(1)
    models=dict(foreground_quality=fg_model,class_logits=cls_model)
    save_json(out/'models.json',models);return models

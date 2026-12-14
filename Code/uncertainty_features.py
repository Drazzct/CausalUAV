"""Prediction-only features and train-only supervision for uncertainty calibration."""
import hashlib
import math
import numpy as np
import torch
from torchvision.ops import box_iou,batched_nms
from uncertainty_sweep import prepare_groups
from uncertainty_variants import apply_variant
from uncertainty_consensus import entropy
from region_refiner import read_ignore

NAMES=['score_logit','cx','cy','log_width','log_height','log_area','log_aspect','border',
       'crop_view','group_entropy','consensus_own','consensus_margin','cross_any_iou',
       'cross_own_iou','cross_own_score','cross_class_agreement']
NAMES += [f'full_evidence_{i}' for i in range(10)]+[f'crop_evidence_{i}' for i in range(10)]
NAMES += [f'class_{i}' for i in range(10)]


def partition(path):
    group=path.rsplit('/',1)[-1].split('_')[0]
    code=int(hashlib.sha256(('uncertainty-train-v1:'+group).encode()).hexdigest()[:8],16)
    return 'tune' if code%5==0 else 'fit'


def reference_scores(pred,groups,recipe):
    """The locked 69.008% score correction before its final NMS."""
    scores=pred[:,4].clone()
    for g in groups:
        u=g['uncertainty']
        if u<recipe['uncertain_entropy']:continue
        evidence=torch.tensor([g['full_evidence'],g['crop_evidence']])
        active=int((evidence.max(0).values>0).sum())
        dist=evidence/evidence.sum(1,keepdim=True).clamp(min=1e-12)
        h=torch.tensor([entropy(v,active) for v in dist])
        weights=(recipe['reliability_floor']+1-h).clamp(min=recipe['reliability_floor'])*evidence.max(1).values
        weights*=torch.tensor([recipe['full_prior'],recipe['crop_prior']])
        pooled=(dist*weights[:,None]).sum(0)/weights.sum()
        idx=g['candidates'];scores[idx]*=1-recipe['score_penalty']*u*(1-pooled[pred[idx,5].long()])
    return scores


def extract(candidates,n_full,shape,recipe):
    """No labels, GT boxes or annotation paths enter this function."""
    p=torch.as_tensor(candidates,dtype=torch.float32).reshape(-1,6)
    n=len(p);h,w=shape
    if not 0<=n_full<=n:raise ValueError('Invalid full/crop boundary')
    if not n:return np.empty((0,len(NAMES)),np.float32),[],torch.empty(0)
    if not torch.isfinite(p).all():raise ValueError('Nonfinite prediction')
    groups=prepare_groups(p,n_full,recipe['cluster_iou'])
    scores=reference_scores(p,groups,recipe)
    widths=(p[:,2]-p[:,0]).clamp(min=1)/w;heights=(p[:,3]-p[:,1]).clamp(min=1)/h
    cx=(p[:,0]+p[:,2])/2/w;cy=(p[:,1]+p[:,3])/2/h
    border=torch.stack([cx,cy,1-cx,1-cy]).min(0).values.clamp(min=0)
    conf=p[:,4].clamp(1e-5,1-1e-5)
    features=torch.zeros(n,len(NAMES));features[:,0]=torch.logit(conf)
    features[:,1:8]=torch.stack([cx,cy,widths.log(),heights.log(),(widths*heights).log(),
        (widths/heights).log(),border],1)
    features[n_full:,8]=1
    features[torch.arange(n),36+p[:,5].long()]=1
    # Default evidence for single-view/nonambiguous proposals.
    features[:,10]=1
    for g in groups:
        idx=g['candidates'];e=torch.tensor([g['full_evidence'],g['crop_evidence']])
        d=e/e.sum(1,keepdim=True).clamp(min=1e-12);pool=d.mean(0)
        own=pool[p[idx,5].long()];features[idx,9]=g['uncertainty'];features[idx,10]=own
        top=pool.topk(2).values
        features[idx,11]=own-torch.where(own>=top[0],top[1],top[0])
        features[idx,16:26]=d[0];features[idx,26:36]=d[1]
    # Nonambiguous rows still carry their original class evidence in their view.
    missing=features[:,16:36].sum(1)==0
    ids=torch.where(missing)[0];features[ids,16+(p[ids,5].long())+features[ids,8].long()*10]=1
    if n_full and n_full<n:
        pair=box_iou(p[:n_full,:4],p[n_full:,:4])
        for indices,other,overlap in [(torch.arange(n_full),torch.arange(n_full,n),pair),
                                      (torch.arange(n_full,n),torch.arange(n_full),pair.T)]:
            best,idx=overlap.max(1);other_cls=p[other,5].long()
            features[indices,12]=best
            features[indices,15]=(p[indices,5].long()==other_cls[idx]).float()
            same=p[indices,5].long()[:,None]==other_cls[None]
            matched,idx=(overlap*same).max(1)
            features[indices,13]=matched
            features[indices,14]=torch.where(matched>0,p[other[idx],4],0)
    if not torch.isfinite(features).all():raise RuntimeError('Nonfinite uncertainty feature')
    return features.numpy(),groups,scores


def targets(pred,gt,classes,ignored):
    """TRAIN-only foreground, conditional class and localization-quality targets."""
    p=torch.as_tensor(pred,dtype=torch.float32).reshape(-1,6)
    g=torch.as_tensor(gt,dtype=torch.float32).reshape(-1,4);c=torch.as_tensor(classes).long()
    n=len(p);fg=torch.zeros(n);cls=torch.zeros(n,dtype=torch.long);quality=torch.zeros(n)
    valid=torch.ones(n,dtype=torch.bool)
    if len(g) and n:
        overlaps=box_iou(p[:,:4],g);best,match=overlaps.max(1)
        fg=(best>=.5).float();cls=c[match];valid=(best<.3)|(best>=.5)
        same=p[:,5].long()[:,None]==c[None]
        quality=(overlaps*same).max(1).values
    if len(ignored) and n:
        ignored=torch.as_tensor(ignored,dtype=torch.float32).reshape(-1,4)
        area=(p[:,2:4]-p[:,:2]).clamp(min=0).prod(1).clamp(min=1e-6)
        inter=(torch.minimum(p[:,None,2:4],ignored[None,:,2:])-torch.maximum(p[:,None,:2],ignored[None,:,:2])).clamp(min=0).prod(2)
        valid&=(inter/area[:,None]).max(1).values<.5
    valid&=((p[:,2:4]-p[:,:2])>0).all(1)
    return fg.numpy(),cls.numpy(),quality.numpy(),valid.numpy()


def finish(pred,scores,quality,policy):
    """Final NMS can use a bounded train-estimated localization uncertainty."""
    indices=torch.where(scores>=.20)[0]
    if not len(indices):return pred[:0].clone(),indices
    delta=policy.get('nms_delta',0.)
    if not delta:
        kept=batched_nms(pred[indices,:4],scores[indices],pred[indices,5].long(),.50)
        indices=indices[kept[:300]]
    else:
        order=indices[torch.argsort(scores[indices],descending=True,stable=True)];keep=[]
        while len(order) and len(keep)<300:
            first=order[0];keep.append(int(first));rest=order[1:]
            if not len(rest):break
            overlap=box_iou(pred[first:first+1,:4],pred[rest,:4])[0]
            uncertain=1-(quality[first]+quality[rest])/2
            threshold=(.50+delta*uncertain).clamp(.40,.60)
            suppress=(pred[rest,5]==pred[first,5])&(overlap>threshold)
            order=rest[~suppress]
        indices=torch.tensor(keep,dtype=torch.long)
    out=pred[indices].clone();out[:,4]=scores[indices]
    return out,indices


def apply_policy(pred,base_scores,features,estimates,n_full,shape,policy):
    """Uses frozen train-fitted estimates; never receives GT or evaluation labels."""
    p=torch.as_tensor(pred,dtype=torch.float32).reshape(-1,6)
    scores=base_scores.clone();n=len(p)
    if not n:return p.clone()
    foreground=torch.as_tensor(estimates['foreground']).float().clamp(1e-5,1-1e-5)
    distribution=torch.as_tensor(estimates['classes']).float().clamp(1e-5,1-1e-5)
    quality=torch.as_tensor(estimates['quality']).float().clamp(.01,.99)
    own=distribution[torch.arange(n),p[:,5].long()]
    alpha_fg=policy.get('fg_alpha',0.);alpha_cls=policy.get('cls_alpha',0.)
    if alpha_fg:scores=scores.clamp(min=1e-6).pow(1-alpha_fg)*foreground.pow(alpha_fg)
    if alpha_cls:
        # Conditional class correction only in ambiguous full/crop groups.
        mask=torch.as_tensor(features[:,9])>=.5
        scores[mask]=scores[mask].clamp(min=1e-6).pow(1-alpha_cls)*own[mask].pow(alpha_cls)
    out,kept=finish(p,scores,quality,policy)
    strength=policy.get('vote_alpha',0.)
    if strength and len(out) and n_full and n_full<n:
        # At most one full and one crop representative per anchor: repeated tiles
        # cannot multiply their family's voting strength.
        overlap=box_iou(out[:,:4],p[:,:4])
        for j,original in enumerate(kept):
            valid=(p[:,5]==out[j,5])&(overlap[j]>=.70)&(scores>=.20)
            representatives=[]
            for ids in [torch.arange(n_full),torch.arange(n_full,n)]:
                ids=ids[valid[ids]]
                if not len(ids):break
                weight=scores[ids]*quality[ids]/(1-quality[ids]+.05)
                representatives.append(int(ids[weight.argmax()]))
            if len(representatives)!=2:continue
            ids=torch.tensor(representatives);weight=scores[ids]*quality[ids]/(1-quality[ids]+.05)
            fused=(p[ids,:4]*weight[:,None]).sum(0)/weight.sum().clamp(min=1e-6)
            out[j,:4]=(1-strength)*out[j,:4]+strength*fused
        h,w=shape;out[:,[0,2]]=out[:,[0,2]].clamp(0,w);out[:,[1,3]]=out[:,[1,3]].clamp(0,h)
        # Geometry can change overlap; final fixed NMS removes new duplicates.
        out,_=finish(out,out[:,4],quality[kept],policy)
    return out

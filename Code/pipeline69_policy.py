"""One prediction-only foreground/class/geometry policy for the 69.2 pipeline."""
import torch
from torchvision.ops import box_iou,batched_nms
from uncertainty_features import finish
from class_reassignment import checked_gate,reassign_final

DEFAULT_POLICY=dict(fg_alpha=.25,cls_alpha=.25,vote_alpha=.50,vote_iou=.70,geometry='coupled',nms_iou=.50,max_det=300,reassignment=None)


def checked_policy(policy):
    result={**DEFAULT_POLICY,**policy}
    if set(result)!=set(DEFAULT_POLICY):raise ValueError('Unknown inference parameter')
    for key in ['fg_alpha','cls_alpha','vote_alpha','vote_iou','nms_iou']:
        if not 0<=result[key]<=1:raise ValueError(f'Invalid {key}')
    if not isinstance(result['max_det'],int) or not 1<=result['max_det']<=3000:raise ValueError('Invalid max_det')
    if result['geometry'] not in ['coupled','vote_preclass','all_preclass']:raise ValueError('Invalid geometry source')
    result['reassignment']=checked_gate(result['reassignment'])
    return result


def finish_configured(pred,scores,quality,cfg):
    if cfg['nms_iou']==.50 and cfg['max_det']==300:return finish(pred,scores,quality,{})
    ids=torch.where(scores>=.20)[0]
    if not len(ids):return pred[:0].clone(),ids
    keep=batched_nms(pred[ids,:4],scores[ids],pred[ids,5].long(),cfg['nms_iou'])[:cfg['max_det']]
    ids=ids[keep];out=pred[ids].clone();out[:,4]=scores[ids]
    return out,ids


def apply_pipeline(pred,base_scores,estimates,class_probabilities,n_full,shape,policy,raw_logits=None,return_audit=False):
    cfg=checked_policy(policy);p=torch.as_tensor(pred,dtype=torch.float32).reshape(-1,6)
    if not 0<=n_full<=len(p):raise ValueError('Invalid full/crop boundary')
    if not len(p):
        return (p.clone(),dict(input_boxes=0,output_boxes=0,proposed_switches=0,retained_switches=0,changes=[])) if return_audit else p.clone()
    fg=torch.as_tensor(estimates['foreground']).float().clamp(1e-5,1-1e-5)
    q=torch.as_tensor(estimates['quality']).float().clamp(.01,.99)
    probs=torch.as_tensor(class_probabilities).float().clamp(1e-5,1-1e-5)
    fg_scores=base_scores.clone()
    if cfg['fg_alpha']:fg_scores=fg_scores.clamp(min=1e-6).pow(1-cfg['fg_alpha'])*fg.pow(cfg['fg_alpha'])
    scores=fg_scores.clone()
    if cfg['cls_alpha']:
        own=probs[torch.arange(len(p)),p[:,5].long()]
        scores=scores.clamp(min=1e-6).pow(1-cfg['cls_alpha'])*own.pow(cfg['cls_alpha'])
    anchor_scores=fg_scores if cfg['geometry']=='all_preclass' else scores
    voting_scores=scores if cfg['geometry']=='coupled' else fg_scores
    out,kept=finish_configured(p,anchor_scores,q,cfg)
    out[:,4]=scores[kept]
    if cfg['vote_alpha'] and len(out) and n_full and n_full<len(p):
        overlap=box_iou(out[:,:4],p[:,:4])
        for j in range(len(out)):
            valid=(p[:,5]==out[j,5])&(overlap[j]>=cfg['vote_iou'])&(voting_scores>=.20)
            representatives=[]
            for ids in [torch.arange(n_full),torch.arange(n_full,len(p))]:
                ids=ids[valid[ids]]
                if not len(ids):break
                weight=voting_scores[ids]*q[ids]/(1-q[ids]+.05)
                representatives.append(int(ids[weight.argmax()]))
            if len(representatives)!=2:continue
            ids=torch.tensor(representatives);weight=voting_scores[ids]*q[ids]/(1-q[ids]+.05)
            fused=(p[ids,:4]*weight[:,None]).sum(0)/weight.sum().clamp(min=1e-6)
            out[j,:4]=(1-cfg['vote_alpha'])*out[j,:4]+cfg['vote_alpha']*fused
        h,w=shape;out[:,[0,2]]=out[:,[0,2]].clamp(0,w);out[:,[1,3]]=out[:,[1,3]].clamp(0,h)
    out,final_kept=finish_configured(out,out[:,4],q[kept],cfg)
    audit=dict(input_boxes=len(out),output_boxes=len(out),proposed_switches=0,retained_switches=0,changes=[])
    if cfg['reassignment'] is not None:
        if raw_logits is None:raise ValueError('Reassignment requires exact aligned raw logits')
        out,audit=reassign_final(out,kept[final_kept],p,probs,fg,raw_logits,n_full,cfg)
    return (out,audit) if return_audit else out


def stop_after_gain(candidate,baseline,min_delta_pp):
    if min_delta_pp<=0:raise ValueError('Gain threshold must be positive')
    return 100*(candidate['AP50']-baseline['AP50'])>=min_delta_pp

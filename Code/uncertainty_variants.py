"""Second exploratory validation sweep: pooling, score policy and final merge.

Predictions only enter score correction; validation GT is used for AP selection.
This round is adaptive to the previous validation sweep, not independent testing.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import torch
from uncertainty_consensus import RECIPE, entropy
from uncertainty_sweep import prepare_groups, verify_snapshot
from validate_sliced_hraf import merge_predictions
from region_common import digest, save_json, local_ap

BASE={**RECIPE,'cluster_iou':.85,'pool':'reliability','policy':'all',
      'full_prior':1.,'crop_prior':1.,'use_rerank':True}


def configurations():
    changes=[
        ('reference_69011',{}),
        ('pool_equal',dict(pool='equal')),
        ('pool_confidence',dict(pool='confidence')),
        ('pool_entropy',dict(pool='entropy')),
        ('protect_winner050',dict(policy='protect_winner')),
        ('protect_winner075',dict(policy='protect_winner',score_penalty=.75)),
        ('margin_penalty050',dict(policy='margin')),
        ('full_prior150',dict(full_prior=1.5)),
        ('crop_prior150',dict(crop_prior=1.5)),
        ('rerank_nms045',dict(final_iou=.45)),
        ('rerank_nms055',dict(final_iou=.55)),
        ('rerank_nms060',dict(final_iou=.60)),
        ('baseline_nms045',dict(use_rerank=False,final_iou=.45)),
        ('baseline_nms055',dict(use_rerank=False,final_iou=.55)),
        ('baseline_nms060',dict(use_rerank=False,final_iou=.60)),
        ('rerank_maxdet500',dict(max_det=500)),
        ('baseline_maxdet500',dict(use_rerank=False,max_det=500)),
        ('cluster090',dict(cluster_iou=.90)),
    ]
    return [dict(name=n,recipe={**BASE,**v}) for n,v in changes]


def apply_variant(candidates, groups, recipe):
    """Score-only rerank, followed by declared class-aware NMS. No GT arguments."""
    p=candidates.detach().cpu().float().reshape(-1,6).clone();count=0;changed=0
    if recipe['use_rerank']:
        for g in groups:
            u=g['uncertainty']
            if u<recipe['uncertain_entropy']:continue
            evidence=torch.tensor([g['full_evidence'],g['crop_evidence']],dtype=torch.float32)
            active=int((evidence.max(0).values>0).sum())
            distributions=evidence/evidence.sum(1,keepdim=True).clamp(min=1e-12)
            h=torch.tensor([entropy(v,active) for v in distributions])
            certainty=(recipe['reliability_floor']+1-h).clamp(min=recipe['reliability_floor'])
            if recipe['pool']=='reliability':weights=certainty*evidence.max(1).values
            elif recipe['pool']=='equal':weights=torch.ones(2)
            elif recipe['pool']=='confidence':weights=evidence.max(1).values
            elif recipe['pool']=='entropy':weights=certainty
            else:raise ValueError('Unknown pooling')
            weights*=torch.tensor([recipe['full_prior'],recipe['crop_prior']])
            pooled=(distributions*weights[:,None]).sum(0)/weights.sum().clamp(min=1e-12)
            idx=g['candidates'];own=pooled[p[idx,5].long()]
            if recipe['policy']=='all':penalty=1-own
            elif recipe['policy']=='protect_winner':
                penalty=torch.where(own>=pooled.max()-1e-8,torch.zeros_like(own),1-own)
            elif recipe['policy']=='margin':penalty=(pooled.max()-own).clamp(min=0)
            else:raise ValueError('Unknown penalty policy')
            factor=1-recipe['score_penalty']*u*penalty
            p[idx,4]*=factor;count+=1;changed+=int((factor<1).sum())
    result=merge_predictions(p[p[:,4]>=recipe['conf']],recipe['final_iou'],recipe['max_det'])
    return result,dict(groups=count,score_changed_rows=changed,output_detections=len(result),
                       images_reaching_cap=int(len(result)==recipe['max_det']))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--code',type=Path,required=True);a=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use Slurm CPU')
    torch.set_num_threads(1);root=Path(__file__).resolve().parent;seal=verify_snapshot(root)
    out=a.code/'runs'/('uncertainty_variants_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False)
    cache=a.code/'runs/crop_sweep_109113/crop768.jsonl'
    original=json.loads((a.code/'runs/crop_sweep_109113/summary.json').read_text())
    previous=json.loads((a.code/'runs/uncertainty_sweep_109160/summary.json').read_text())
    if not original['complete'] or not previous['complete']:raise RuntimeError('Incomplete reference')
    sha=digest(cache)
    if sha!=previous['protocol']['cache_sha256']:raise RuntimeError('Cache changed')
    configs=configurations()
    protocol=dict(configurations=configs,seal=seal,cache_sha256=sha,
        source_checkpoint_sha256=original['source']['sha256'],previous_search_job=109160,
        previous_selected=previous['selected']['name'],validation_hyperparameter_search=True,
        adaptive_across_rounds=True,adaptive_within_this_round=False,independent_test=False,
        unchanged=dict(conf=.20,images=548,instances=38759,FP32_cached_predictions=True),
        limitations='Per-view conf=0.20/NMS=0.50/max_det=300 already applied during export; final-merge sweeps cannot recover discarded proposals.')
    save_json(out/'protocol.json',protocol)
    raw=[json.loads(line) for line in cache.open()]
    baseline=local_ap(raw)
    for k in ['AP50','AP75','AP50_95']:
        if abs(baseline[k]-previous['baseline'][k])>1e-7:raise RuntimeError('Baseline AP drift')
    candidates=[torch.tensor(r['candidates'],dtype=torch.float32).reshape(-1,6) for r in raw]
    for pred,r in zip(candidates,raw):
        got=merge_predictions(pred[pred[:,4]>=.20],.50,300)
        expected=torch.tensor(r['merged'],dtype=torch.float32).reshape(-1,6)
        if got.shape!=expected.shape or not torch.allclose(got,expected,atol=1e-5,rtol=0):raise RuntimeError('Baseline boxes drift')
    report=dict(complete=False,protocol=protocol,baseline=baseline,previous_best=previous['selected'],evaluations=[],selected=None)
    save_json(out/'summary.json',report);groups={};started=time.perf_counter()
    for iou in sorted(set(c['recipe']['cluster_iou'] for c in configs)):
        groups[iou]=[]
        for index,(pred,r) in enumerate(zip(candidates,raw),1):
            groups[iou].append(prepare_groups(pred,len(r['full']),iou))
            if index%100==0:print('GROUPS',iou,index,'/548',flush=True)
    with (out/'results.csv').open('w') as stream:
        fields=['name','AP50','AP75','AP50_95','delta_AP50_pp','delta_previous_best_pp','pool','policy','full_prior','crop_prior',
                'use_rerank','cluster_iou','final_iou','max_det','score_penalty','seconds']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();stream.flush()
        for config in configs:
            stage=time.perf_counter();records=[];counts=dict(groups=0,score_changed_rows=0,output_detections=0,images_reaching_cap=0)
            for r,pred,g in zip(raw,candidates,groups[config['recipe']['cluster_iou']]):
                changed,c=apply_variant(pred,g,config['recipe'])
                records.append(dict(gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],merged=changed.tolist()))
                for k in counts:counts[k]+=c[k]
            metric=local_ap(records)
            if config['name']=='reference_69011':
                for k in ['AP50','AP75','AP50_95']:
                    if abs(metric[k]-previous['selected'][k])>1e-7:raise RuntimeError('Reference 69.011% did not reproduce')
            row=dict(name=config['name'],recipe=config['recipe'],**metric,**counts,
                delta_AP50_pp=100*(metric['AP50']-baseline['AP50']),
                delta_previous_best_pp=100*(metric['AP50']-previous['selected']['AP50']),
                fitness=.5*metric['AP50']+.5*metric['AP50_95'],seconds=time.perf_counter()-stage)
            report['evaluations'].append(row);save_json(out/'summary.json',report)
            flat={**row,**config['recipe']};writer.writerow({k:flat[k] for k in fields});stream.flush()
            print('VARIANT RESULT',json.dumps(row),flush=True)
    winner=max(report['evaluations'],key=lambda r:(r['AP50'],r['fitness']))
    report.update(complete=True,selected=winner,seconds=time.perf_counter()-started,
        selection='Maximum validation AP50; fitness breaks ties; includes unchanged previous-best control')
    verify_snapshot(root)
    if digest(cache)!=sha:raise RuntimeError('Cache changed during evaluation')
    save_json(out/'summary.json',report)
    save_json(out/'best_recipe.json',dict(name=winner['name'],recipe=winner['recipe'],metrics=winner,
        validation_tuned=True,independent_test=False,source_checkpoint_sha256=original['source']['sha256']))
    print('VARIANTS COMPLETE',winner['name'],'AP50',100*winner['AP50'],flush=True)


if __name__=='__main__':main()

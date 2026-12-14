"""Small, predeclared VALIDATION configuration search on frozen full/crop predictions.

No labels enter grouping or score correction. Selecting a recipe by validation AP
is explicitly hyperparameter tuning; its score is not an independent test result.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import torch
from uncertainty_consensus import RECIPE, entropy, transform
from validate_sliced_hraf import merge_predictions
from region_common import digest, save_json, local_ap


def configurations():
    changes = [
        ('original', {}),
        ('penalty025', dict(score_penalty=.25)),
        ('penalty075', dict(score_penalty=.75)),
        ('penalty100', dict(score_penalty=1.)),
        ('cluster065', dict(cluster_iou=.65)),
        ('cluster085', dict(cluster_iou=.85)),
        ('entropy025', dict(uncertain_entropy=.25)),
        ('entropy075', dict(uncertain_entropy=.75)),
        ('floor001', dict(reliability_floor=.01)),
        ('floor030', dict(reliability_floor=.30)),
        ('strict_cluster_strong_penalty', dict(cluster_iou=.85, score_penalty=.75)),
    ]
    return [dict(name=name, recipe={**RECIPE, **params}) for name, params in changes]


def prepare_groups(candidates, n_full, cluster_iou):
    # Grouping is independent of entropy threshold, score penalty and floor.
    # Retain every ambiguous two-view group, then apply each declared recipe.
    _, groups = transform(candidates, n_full,
        {**RECIPE, 'cluster_iou':cluster_iou, 'uncertain_entropy':0., 'score_penalty':0.})
    return groups


def rerank(candidates, groups, recipe):
    """Label-free score correction only; never changes a box or class."""
    p = candidates.detach().cpu().float().reshape(-1,6).clone()
    count=0; changed=0
    for group in groups:
        u = group['uncertainty']
        if u < recipe['uncertain_entropy']: continue
        evidence=torch.tensor([group['full_evidence'],group['crop_evidence']],dtype=torch.float32)
        active=int((evidence.max(0).values>0).sum())
        distributions=evidence/evidence.sum(1,keepdim=True).clamp(min=1e-12)
        h=torch.tensor([entropy(v,active) for v in distributions])
        reliability=(recipe['reliability_floor']+1-h).clamp(min=recipe['reliability_floor'])*evidence.max(1).values
        pooled=(distributions*reliability[:,None]).sum(0)/reliability.sum().clamp(min=1e-12)
        idx=group['candidates'];cls=p[idx,5].long()
        factor=1-recipe['score_penalty']*u*(1-pooled[cls])
        p[idx,4]*=factor;count+=1;changed+=int((factor<1).sum())
    below=int((p[:,4]<recipe['conf']).sum())
    result=merge_predictions(p[p[:,4]>=recipe['conf']],recipe['final_iou'],recipe['max_det'])
    return result, dict(groups=count, score_changed_rows=changed, rows_below_conf=below)


def verify_snapshot(root):
    for line in (root/'adapter.sha256').read_text().splitlines():
        sha,rel=line.split(maxsplit=1)
        if not (root/rel).resolve().is_relative_to(root) or digest(root/rel)!=sha:
            raise RuntimeError(f'Changed snapshot: {rel}')
    return digest(root/'adapter.sha256')


def main():
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Use Slurm CPU')
    torch.set_num_threads(1);root=Path(__file__).resolve().parent;seal=verify_snapshot(root)
    out=a.code/'runs'/('uncertainty_sweep_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False)
    cache=a.code/'runs/crop_sweep_109113/crop768.jsonl'
    reference=json.loads((a.code/'runs/crop_sweep_109113/summary.json').read_text())
    previous=json.loads((a.code/'runs/uncertainty_consensus_109117/summary.json').read_text())
    if not reference['complete'] or not previous['complete']: raise RuntimeError('Incomplete source experiment')
    cache_sha=digest(cache);configs=configurations()
    prior_protocol=json.loads((a.code/'runs/uncertainty_consensus_109117/protocol.json').read_text())
    if cache_sha != prior_protocol['cache_sha256']: raise RuntimeError('Reference cache changed')
    protocol=dict(source_checkpoint_sha256=reference['source']['sha256'], cache_sha256=cache_sha,
        seal=seal, configurations=configs, adaptive_search=False, validation_hyperparameter_search=True,
        label_fitted_weights=False, selected_on_validation_AP=True, independent_test=False,
        unchanged=dict(conf=.20,nms_iou=.50,max_det=300,images=548,instances=38759),
        note='Predeclared small search; all results retained. Score reranking only. No training or checkpoint changes.')
    save_json(out/'protocol.json',protocol)
    raw=[json.loads(line) for line in cache.open()]
    if len(raw)!=548 or sum(len(r['gt_classes']) for r in raw)!=38759: raise RuntimeError('Wrong validation coverage')
    candidates=[torch.tensor(r['candidates'],dtype=torch.float32).reshape(-1,6) for r in raw]
    for r,pred in zip(raw,candidates):
        got=merge_predictions(pred[pred[:,4]>=.20],.50,300)
        expected=torch.tensor(r['merged'],dtype=torch.float32).reshape(-1,6)
        if got.shape!=expected.shape or not torch.allclose(got,expected,atol=1e-5,rtol=0):
            raise RuntimeError('Baseline predictions drifted')
    baseline=local_ap(raw)
    for k in ['AP50','AP75','AP50_95']:
        if abs(baseline[k]-reference['source']['metrics'][k])>1e-6: raise RuntimeError('Baseline AP drift')
    result=dict(complete=False,protocol=protocol,baseline=baseline,evaluations=[],selected=None)
    save_json(out/'summary.json',result)
    print('BASELINE',json.dumps(baseline),flush=True)
    groups={};start=time.perf_counter()
    for iou in sorted(set(c['recipe']['cluster_iou'] for c in configs)):
        stage=time.perf_counter();groups[iou]=[]
        for index,(r,pred) in enumerate(zip(raw,candidates),1):
            groups[iou].append(prepare_groups(pred,len(r['full']),iou))
            if index%100==0: print('GROUPS',iou,index,'/548',flush=True)
        print('GROUPS COMPLETE',iou,'seconds',time.perf_counter()-stage,flush=True)
    with (out/'results.csv').open('w') as stream:
        fields=['name','AP50','AP75','AP50_95','delta_AP50_pp','fitness','cluster_iou','uncertain_entropy',
                'score_penalty','reliability_floor','groups','score_changed_rows','rows_below_conf','seconds']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();stream.flush()
        for config in configs:
            stage=time.perf_counter();records=[];stats=dict(groups=0,score_changed_rows=0,rows_below_conf=0)
            for r,pred,group in zip(raw,candidates,groups[config['recipe']['cluster_iou']]):
                updated,count=rerank(pred,group,config['recipe'])
                records.append(dict(gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],merged=updated.tolist()))
                for k in stats: stats[k]+=count[k]
            metric=local_ap(records)
            if config['name']=='original':
                for k in ['AP50','AP75','AP50_95']:
                    if abs(metric[k]-previous['evaluations']['uncertainty_rerank'][k])>1e-7:
                        raise RuntimeError('Original rerank did not reproduce')
            row=dict(name=config['name'],recipe=config['recipe'],**metric,**stats,
                     delta_AP50_pp=100*(metric['AP50']-baseline['AP50']),
                     fitness=.5*metric['AP50']+.5*metric['AP50_95'],seconds=time.perf_counter()-stage)
            result['evaluations'].append(row);save_json(out/'summary.json',result)
            flat={**row,**config['recipe']};writer.writerow({k:flat[k] for k in fields});stream.flush()
            print('SWEEP RESULT',json.dumps(row),flush=True)
    winner=max(result['evaluations'],key=lambda r:(r['AP50'],r['fitness']))
    result.update(complete=True,selected=winner,selection='Highest validation AP50, fitness breaks exact ties',
        seconds=time.perf_counter()-start,validation_tuning=True,
        note='Best AP is selected on the same validation set; evaluate frozen recipe on untouched test before a generalization claim.')
    verify_snapshot(root)
    if digest(cache)!=cache_sha: raise RuntimeError('Cache changed during sweep')
    save_json(out/'summary.json',result)
    save_json(out/'best_recipe.json',dict(recipe=winner['recipe'],name=winner['name'],metrics=winner,
        source_checkpoint_sha256=reference['source']['sha256'],validation_tuned=True,independent_test=False))
    print('SWEEP COMPLETE',winner['name'],'AP50',100*winner['AP50'],'out',out,flush=True)


if __name__=='__main__':main()

"""One validation evaluation of the recipe already selected and locked on TRAIN."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from region_common import digest,save_json,local_ap
from uncertainty_sweep import prepare_groups,verify_snapshot
from uncertainty_variants import apply_variant


def load_locked(path):
    locked=json.loads(path.read_text())
    if digest(path)!=path.with_suffix('.sha256').read_text().strip():raise RuntimeError('Locked recipe changed')
    if not locked['complete'] or locked['selection_split']!='train' or locked['validation_metrics_used_for_selection']:
        raise RuntimeError('Recipe must be selected on train only')
    return locked


def main():
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--selection-job',required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use Slurm CPU')
    torch.set_num_threads(1);root=Path(__file__).resolve().parent;seal=verify_snapshot(root)
    selection=a.code/'runs'/('rerank_train_selection_'+a.selection_job)
    path=selection/'locked_recipe.json';locked=load_locked(path)
    if locked['seal']!=seal or digest(selection/'summary.json')!=locked['train_summary_sha256']:
        raise RuntimeError('Train selection provenance changed')
    out=selection/'validation_locked';out.mkdir(parents=True,exist_ok=False)
    cache=a.code/'runs/crop_sweep_109113/crop768.jsonl'
    prior=json.loads((a.code/'runs/uncertainty_consensus_109117/protocol.json').read_text())
    sha=digest(cache)
    if sha!=prior['cache_sha256'] or locked['source_checkpoint_sha256']!=prior['source_sha256']:
        raise RuntimeError('Validation cache does not match detector')
    protocol=dict(locked_recipe_sha256=digest(path),recipe=locked['recipe'],selection_split='train',
        validation_recipe_count=1,validation_cache_sha256=sha,seal=seal,
        prior_validation_exploration=True,independent_test=False,
        note='The numerical recipe is locked on train. Validation evaluates only that recipe plus unchanged baseline; no fallback or reselection after observing val AP.')
    save_json(out/'protocol.json',protocol)
    raw=[json.loads(line) for line in cache.open()]
    if any('/VisDrone2019-DET-val/images/' not in r['image'] for r in raw):raise RuntimeError('Wrong validation split')
    transformed=[];start=time.perf_counter()
    for i,r in enumerate(raw,1):
        pred=torch.tensor(r['candidates'],dtype=torch.float32).reshape(-1,6)
        groups=prepare_groups(pred,len(r['full']),locked['recipe']['cluster_iou'])
        result,_=apply_variant(pred,groups,locked['recipe'])
        transformed.append(dict(gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],merged=result.tolist()))
        if i%100==0:print('LOCKED VAL',i,'/548',flush=True)
    baseline=local_ap(raw);metric=local_ap(transformed)
    verify_snapshot(root)
    if digest(cache)!=sha or digest(path)!=protocol['locked_recipe_sha256']:raise RuntimeError('Inputs changed')
    report=dict(complete=True,baseline=baseline,selected=metric,recipe=locked['recipe'],train_selected_name=locked['name'],
        delta_AP50_pp=100*(metric['AP50']-baseline['AP50']),selection_split='train',
        validation_metrics_used_for_selection=False,prior_validation_exploration=True,independent_test=False,
        seconds=time.perf_counter()-start,protocol=protocol)
    save_json(out/'summary.json',report)
    print('TRAIN-LOCKED VALIDATION RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()

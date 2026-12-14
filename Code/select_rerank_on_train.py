"""Select one rerank recipe by TRAIN AP50 only; this process never opens val data."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import torch
from uncertainty_variants import BASE,apply_variant,configurations as variants
from uncertainty_sweep import configurations as first_round,prepare_groups,verify_snapshot
from region_common import digest,save_json,local_ap


def candidates():
    choices=[dict(name='unmodified_baseline',recipe={**BASE,'use_rerank':False})]
    choices += [dict(name='round1_'+r['name'],recipe={**BASE,**r['recipe']}) for r in first_round()]
    choices += [dict(name='round2_'+r['name'],recipe=r['recipe']) for r in variants()]
    seen=set();unique=[]
    for row in choices:
        key=json.dumps(row['recipe'],sort_keys=True)
        if key not in seen:unique.append(row);seen.add(key)
    return unique


def validate_train_records(records,expected_images):
    paths=[r['image'] for r in records]
    if len(paths)!=expected_images or len(set(paths))!=len(paths):raise RuntimeError('Wrong train coverage')
    if any('/VisDrone2019-DET-train/images/' not in p for p in paths):
        raise RuntimeError('Validation/test record rejected from train selection')
    if not sum(len(r['gt_classes']) for r in records):raise RuntimeError('No train ground truth')


def choose_winner(rows):
    return max(rows,key=lambda r:(r['AP50'],r['fitness']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--export-job',required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use Slurm CPU')
    torch.set_num_threads(1);root=Path(__file__).resolve().parent;seal=verify_snapshot(root)
    train=a.code/'runs'/('rerank_train_export_'+a.export_job)
    manifest=json.loads((train/'manifest.json').read_text())
    if not manifest['complete'] or manifest['split']!='train' or manifest['images']!=6471:
        raise RuntimeError('Completed train-only export required')
    cache=train/'predictions.jsonl'
    if digest(cache)!=manifest['cache_sha256']:raise RuntimeError('Train cache changed')
    out=a.code/'runs'/('rerank_train_selection_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False)
    configs=candidates()
    protocol=dict(configurations=configs,selection_split='train',train_images=6471,seal=seal,
        train_cache_sha256=manifest['cache_sha256'],export_manifest_sha256=digest(train/'manifest.json'),
        source_checkpoint_sha256=manifest['source_sha256'],validation_metrics_used_for_selection=False,
        prior_validation_exploration=True,unseen_test=False,
        note='Candidate families were explored on val earlier; current numerical selection reads train labels only. Detector previously trained on these train images.')
    save_json(out/'protocol.json',protocol)
    records=[json.loads(line) for line in cache.open()];validate_train_records(records,6471)
    count=sum(len(r['gt_classes']) for r in records);expected=(6471,count)
    predictions=[torch.tensor(r['candidates'],dtype=torch.float32).reshape(-1,6) for r in records]
    baseline=local_ap(records,expected=expected)
    report=dict(complete=False,protocol=protocol,train_baseline=baseline,evaluations=[],selected=None)
    save_json(out/'summary.json',report);groups={};started=time.perf_counter()
    for iou in sorted(set(c['recipe']['cluster_iou'] for c in configs)):
        groups[iou]=[]
        for i,(r,pred) in enumerate(zip(records,predictions),1):
            groups[iou].append(prepare_groups(pred,len(r['full']),iou))
            if i%500==0:print('TRAIN GROUPS',iou,i,'/6471',flush=True)
    with (out/'results.csv').open('w') as stream:
        fields=['name','AP50','AP75','AP50_95','fitness','delta_train_AP50_pp','seconds']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();stream.flush()
        for config in configs:
            start=time.perf_counter();transformed=[]
            for r,pred,g in zip(records,predictions,groups[config['recipe']['cluster_iou']]):
                result,_=apply_variant(pred,g,config['recipe'])
                transformed.append(dict(gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],merged=result.tolist()))
            metric=local_ap(transformed,expected=expected)
            if config['name']=='unmodified_baseline':
                for k in ['AP50','AP75','AP50_95']:
                    if abs(metric[k]-baseline[k])>1e-7:raise RuntimeError('Train baseline changed')
            row=dict(name=config['name'],recipe=config['recipe'],**metric,fitness=.5*metric['AP50']+.5*metric['AP50_95'],
                delta_train_AP50_pp=100*(metric['AP50']-baseline['AP50']),seconds=time.perf_counter()-start)
            report['evaluations'].append(row);save_json(out/'summary.json',report)
            writer.writerow({k:row[k] for k in fields});stream.flush()
            print('TRAIN RECIPE',json.dumps(row),flush=True)
    winner=choose_winner(report['evaluations']);verify_snapshot(root)
    if digest(cache)!=manifest['cache_sha256']:raise RuntimeError('Train cache changed during selection')
    report.update(complete=True,selected=winner,seconds=time.perf_counter()-started)
    save_json(out/'summary.json',report)
    locked=dict(complete=True,recipe=winner['recipe'],name=winner['name'],selection_split='train',
        train_metrics=winner,train_summary_sha256=digest(out/'summary.json'),
        train_cache_sha256=manifest['cache_sha256'],source_checkpoint_sha256=manifest['source_sha256'],seal=seal,
        validation_metrics_used_for_selection=False,prior_validation_exploration=True)
    path=out/'locked_recipe.json';save_json(path,locked)
    (out/'locked_recipe.sha256').write_text(digest(path)+'\n')
    print('TRAIN SELECTION LOCKED',winner['name'],path,flush=True)


if __name__=='__main__':main()

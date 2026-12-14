"""Per-detector export, TRAIN-only uncertainty fit and fixed-policy VAL report."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from region_common import digest, save_json, local_ap
from uncertainty_sweep import verify_snapshot
from sweep_common import ROOT, load_suite
from pipeline69 import Pipeline69, read_cache, prepare_records, metrics, bundle
from pipeline69_fit import fit_calibrators
from validate_sliced_hraf import merge_predictions


def status(output,stage,**extra):
    save_json(Path(output)/'progress.json',dict(stage=stage,time=time.time(),**extra))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--profile',choices=list('ABCDE'),required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use the five-job Slurm runner')
    torch.set_num_threads(1);verify_snapshot(ROOT);suite=load_suite(args.suite)
    out=args.output.resolve();train=out/'detector';checkpoint=train/'weights/best_map50.pt'
    selection=json.loads((train/'weights/best_map50.json').read_text())
    trained_sha=digest(checkpoint)
    status(out,'prepare_selected_checkpoint',profile=args.profile,epoch=selection['epoch'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=payload.get('ema') or payload.get('model')
    if model is None:raise RuntimeError('Selected checkpoint has no EMA/model')
    from run_hrcd1_experiment import assert_four_scale
    assert_four_scale(model)
    if not hasattr(model.model[1],'bn'):raise RuntimeError('Selected training checkpoint is fused')
    inference=out/'inference_best_map50.pt'
    if inference.exists():raise FileExistsError(inference)
    # Exact already-serialized EMA tensors; exclude the large optimizer payload.
    torch.save(dict(model=model,ema=None,train_args=payload['train_args'],epoch=payload['epoch'],
                    train_metrics=payload['train_metrics'],sweep_source_training_sha256=trained_sha),inference)
    del model,payload;gc.collect()
    source=dict(checkpoint=str(inference),sha256=digest(inference),training_checkpoint=str(checkpoint),
                training_checkpoint_sha256=trained_sha,selection=selection,profile=args.profile)
    save_json(out/'source.json',source)
    cfg=json.loads((ROOT/'uncertainty_template.json').read_text())
    cfg['name']=out.name;cfg['detector']={k:source[k] for k in ['checkpoint','sha256']};cfg['cache']={}
    for split in ['train','val']:
        status(out,'export_'+split,profile=args.profile)
        subprocess.run([sys.executable,'-u',str(ROOT/'export_class_logits.py'),'--code',str(out),
                        '--split',split,'--output-root',str(out/'cache'),'--source-config',str(out/'source.json')],check=True)
        path=out/'cache'/split/'manifest.json';manifest=json.loads(path.read_text())
        if not manifest['complete'] or manifest['source_sha256']!=source['sha256']:
            raise RuntimeError('Wrong/incomplete new-detector export')
        cfg['cache'][split]=dict(manifest=str(path),manifest_sha256=digest(path),cache=manifest['cache'],
                                 cache_sha256=manifest['cache_sha256'])
    status(out,'fit_train_uncertainty',profile=args.profile)
    cfg['models']=fit_calibrators(read_cache(cfg,'train',check_labels=True),cfg,out/'calibration_fit')
    cfg['search']=dict(min_delta_pp=.01,max_rounds=1,stop_on_first_gain=True,
                       validation_used_for_stopping_and_promotion=True,validation_used_for_search_centers=True,
                       independent_test=False,rounds=[dict(name='fixed_policy_no_search',changes=[{}])])
    cfg['diagnostics']=dict(enabled=False)
    policy=cfg['reference_policy']
    if policy.get('reassignment') is not None:raise RuntimeError('Rejected class reassignment must stay disabled')
    lock=dict(complete=True,source_sha256=source['sha256'],models=cfg['models'],policy=policy,
              calibration_epoch_selection_split='train_tune_groups',normalization_and_gradients_split='train_fit_groups',
              inference_policy_fixed_across_runs=True,validation_used_to_fit_calibration=False,
              policy_predeclared_suite_sha256=digest(args.suite))
    save_json(out/'uncertainty_locked.json',lock)
    (out/'uncertainty_locked.sha256').write_text(digest(out/'uncertainty_locked.json')+'\n')
    save_json(out/'pipeline_config.json',cfg)
    status(out,'evaluate_fixed_uncertainty',profile=args.profile)
    val=read_cache(cfg,'val')
    full=local_ap(val,key='full')
    plain=[dict(gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],
                merged=merge_predictions(torch.tensor(r['candidates']).reshape(-1,6),.5,1000).tolist()) for r in val]
    cropped=local_ap(plain)
    pipeline=Pipeline69(cfg);prepared=prepare_records(val,pipeline)
    calibrated=metrics(prepared,policy)
    # The epoch evaluator and export both use FP32, saved EMA rounding, fused
    # inference, batch8, full conf.20/NMS.50/cap300 and exactly the same labels.
    if abs(full['AP50']-selection['AP50'])>1e-4:
        raise RuntimeError(f'Saved full AP differs from checkpoint selection: {full["AP50"]} vs {selection["AP50"]}')
    deploy=out/'pipeline';deploy.mkdir()
    bundle(cfg,policy,calibrated,deploy,'fixed_policy_new_detector')
    bundle_path=deploy/'best_bundle.json';artifact=json.loads(bundle_path.read_text())
    artifact.update(candidate_selection_split='fixed_policy_across_five_runs',
                    calibration_epoch_selection_split='train_tune_groups',inference_policy_tuned_in_this_run=False,
                    detector_checkpoint_selection='best_map50.pt selected by FULL FP32 AP50')
    save_json(bundle_path,artifact)
    comparison=dict(complete=True,profile=args.profile,job=os.environ['SLURM_JOB_ID'],
                    source=source,initial_sha256=suite['initial_sha256'],
                    full=full,full_crop=cropped,full_crop_uncertainty=calibrated,
                    baseline_reference=suite['reference_metrics'],
                    delta_pipeline_reference_AP50_pp=100*(calibrated['AP50']-suite['reference_metrics']['AP50']),
                    pipeline_bundle=str(bundle_path),policy=policy,
                    validation_protocol=dict(imgsz=1536,conf=.2,iou=.5,half=False,
                                             full_max_det=300,crop=768,overlap=.2,final_fusion_max_det=1000),
                    calibration_train_only=True,independent_test=False,
                    full_selection_reproduction_delta_AP50_pp=100*(full['AP50']-selection['AP50']))
    save_json(out/'comparison.json',comparison)
    if digest(out/'uncertainty_locked.json')!=(out/'uncertainty_locked.sha256').read_text().strip():
        raise RuntimeError('Calibration lock changed during evaluation')
    if digest(inference)!=source['sha256']:raise RuntimeError('Detector changed during final evaluation')
    verify_snapshot(ROOT);status(out,'complete',profile=args.profile,comparison=str(out/'comparison.json'))
    print('SWEEP FINAL COMPARISON',json.dumps(comparison),flush=True)


if __name__=='__main__':main()

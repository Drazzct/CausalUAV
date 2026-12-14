"""Seal a native GELAN-E backbone experiment and register it in the shared queue."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time
from region_common import digest,save_json
from sweep_common import ROOT,INITIAL,INITIAL_SHA,recipe
from export_official_gelan import OFFICIAL_SHA
from prepare_gelan_weights import WEIGHTS

REPO=Path('/home/buiminhquan/CausalUAV')
PARENT=REPO/'.worktrees/uav-baseline-benchmark/benchmarks/uav_baselines/suites/baselines_20261022_064558'
META=ROOT/'run_metadata/gelan_latest.json'

def prepare():
    if META.exists():raise RuntimeError('Preserve the already prepared run; do not overwrite it')
    if digest(INITIAL)!=INITIAL_SHA or digest(WEIGHTS)!=OFFICIAL_SHA:
        raise RuntimeError('Generic pretrained checkpoint changed')
    checks=json.loads((ROOT/'run_metadata/gelan_checks.json').read_text())
    if checks.get('status')!='passed':raise RuntimeError('CPU checks must pass first')
    name='hraf_gelane_sampler_x1536_b8_'+time.strftime('%Y%m%d_%H%M%S')
    snapshot=ROOT/'experiments'/name;out=ROOT/'runs'/name
    snapshot.mkdir(parents=True);out.mkdir(parents=True);inventory={}
    def copy(path):
        relative=path.relative_to(ROOT);target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);inventory[str(relative)]=digest(target)
        if digest(path)!=inventory[str(relative)]:raise RuntimeError('Source changed during sealing')
    for pattern in ['*.py','*.txt','*.slurm','uncertainty_template.json','sampler_statistics.json','README_GELAN.md']:
        for path in ROOT.glob(pattern):copy(path)
    for folder in ['ultralytics','tests','vendor/yolov9']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':copy(path)
    suite=json.loads((ROOT/'gelan_reference_suite.json').read_text())
    reference_meta=json.loads((REPO/'.worktrees/hrcd-hraf-sampler-pretrained/Code/run_metadata/sampler_fresh_latest.json').read_text())
    reference_comparison=Path(reference_meta['output'])/'comparison.json'
    reference=json.loads(reference_comparison.read_text())['full_crop_uncertainty']
    suite.update(name=name,code=str(ROOT),outputs=dict(A=str(out)),recipe=recipe('A',out),
        experiment='Native GELAN-E backbone plus original causal HRAF/P2 sampler; no PGI auxiliary loss',
        reference_metrics=reference,reference_comparison=str(reference_comparison),reference_comparison_sha256=digest(reference_comparison),
        historical_reference_job=109778,matched_augmentation_control_job=109859,
        matched_augmentation_control_pipeline=dict(AP50=.69952972,AP75=.54507994,AP50_95=.48898470),
        original_pretrained=str(INITIAL),initial_sha256=INITIAL_SHA,
        official_gelan_checkpoint=str(WEIGHTS),official_gelan_sha256=OFFICIAL_SHA,
        official_source=json.loads((ROOT/'vendor/yolov9/provenance.json').read_text()),
        changes=['YOLOv8x backbone -> native 29-node GELAN-E, official COCO initialization',
                 'Four new 1x1 adapters preserve existing neck channels and semantic scale connections'],
        retained=['causal C2fAttn and confounder dictionary','SPPF/PAN/HRAF and WorldDetect P2-P5',
                  'small/rare-object sampler','TRAIN-only calibration, locked fusion and box voting'],
        augmentation=dict(mosaic=1.,mixup=.4,close_mosaic=0,enabled_through_final_epoch=True),
        checkpoint_selection=dict(best_pt='.5*FULL_AP50+.5*FULL_AP50_95',best_map50_pt='FULL_AP50'),
        evaluation=dict(evaluator='Ultralytics-local-sampler109778',imgsz=1536,conf=.2,iou=.5,
            precision='FP32',crop=768,overlap=.2,calibration_split='TRAIN only',official_visdrone=False),
        attribution_limit='Comparison with 109778 also differs in close_mosaic=10 vs0; 109859 uses continuous Mosaic/MixUp.',
        pgi_auxiliary_detection=False,backbone_frozen=False,pretrained_not_finetuned=True,
        resources=dict(gpus=2,gpu_type='a100_7g.80gb',cpus=16,memory_gb=96,hours=48))
    save_json(snapshot/'suite.json',suite);inventory['suite.json']=digest(snapshot/'suite.json')
    task=dict(id=name,runtime=str(snapshot),output=str(out),metadata=str(META),
        python='/home/buiminhquan/miniconda3/envs/causaluav/bin/python',
        method=dict(id='hraf_gelan_e_sampler',family='custom_visdrone'),
        protocol=dict(evaluator='Ultralytics-local-sampler109778'))
    save_json(snapshot/'queue_task.json',task);inventory['queue_task.json']=digest(snapshot/'queue_task.json')
    seal=snapshot/'adapter.sha256';seal.write_text(''.join(f'{value}  {key}\n' for key,value in sorted(inventory.items())))
    for path in snapshot.rglob('*'):
        if path.is_file():path.chmod(0o444)
    logs=ROOT/'slurm_logs';logs.mkdir(exist_ok=True)
    for suffix in ['out','err']:
        target=out/('live.'+suffix);target.write_text('Prepared GELAN-E VisDrone experiment; waiting for Slurm allocation.\n')
        alias=logs/('gelan.'+suffix)
        if alias.exists() or alias.is_symlink():raise RuntimeError('Live log alias already exists')
        alias.symlink_to(target)
    save_json(META,dict(name=name,snapshot=str(snapshot),output=str(out),job=None,submission='prepared',
        seal_sha256=digest(seal),resources=suite['resources'],recipe=suite['recipe'],
        stderr=str(logs/'gelan.err'),stdout=str(logs/'gelan.out'),
        queue_plan=str(PARENT/'plan.json'),queue_id=name))
    print('PREPARED',name,flush=True)

def queue():
    meta=json.loads(META.read_text());snapshot=Path(meta['snapshot']);key=meta['queue_id']
    subprocess.run(['sha256sum','--check','--quiet','adapter.sha256'],cwd=snapshot,check=True)
    with (REPO/'.slurm_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan=json.loads((PARENT/'plan.json').read_text())
        existing=next((e for e in plan['tasks'] if e['id']==key),None)
        if existing:print('Already queued:',key,existing.get('job_id'));return
        entry=dict(id=key,method='hraf_gelan_e_sampler',dataset='visdrone',status='prepared',
            reason='User requested GELAN-E backbone controlled VisDrone experiment',
            task=str(snapshot/'queue_task.json'),output=meta['output'],job_id=None,import_passed=True,
            evaluator='Ultralytics-local-sampler109778',report_group='custom_recipe')
        offset=next((i for i,e in enumerate(plan['tasks']) if e['status']=='prepared'),len(plan['tasks']))
        plan['tasks'].insert(offset,entry);save_json(PARENT/'plan.json',plan)
        meta.update(submission='queued',queue_registered=True);save_json(META,meta)
    print('QUEUED',key,'under the shared five-job limit',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','queue']);a=p.parse_args()
    prepare() if a.action=='prepare' else queue()

if __name__=='__main__':main()

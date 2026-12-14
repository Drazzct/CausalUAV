"""Seal a fresh sampler run; submit immediately or wait without a Slurm job ID."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from region_common import digest,save_json
from sweep_common import ROOT,INITIAL,INITIAL_SHA,PROFILES,recipe

META=ROOT/'run_metadata/sampler_fresh_latest.json'
ORIGINAL_SUITE=Path('/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf-training-sweep/Code/experiments/hraf_train_sweep_20261018_155235/suite.json')
TRAIN_MANIFEST=Path('/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/runs/prenms_export_109219/train/manifest.json')
TRAIN_SHA='fd8c71555a5a6940d87891702c935394e0a06249f03103e5209baad8229d69c1'


def prepare():
    if META.exists():raise RuntimeError('Preserve existing suite')
    if digest(INITIAL)!=INITIAL_SHA or digest(TRAIN_MANIFEST)!=TRAIN_SHA:raise RuntimeError('Source initialization or TRAIN provenance changed')
    manifest=json.loads(TRAIN_MANIFEST.read_text());counts=[0]*10
    for filename,sha in manifest['labels_sha256'].items():
        p=Path(filename)
        if '/VisDrone2019-DET-train/labels/' not in filename or digest(p)!=sha:raise RuntimeError('TRAIN labels changed')
        for line in p.read_text().splitlines():
            if line.strip():counts[int(line.split()[0])]+=1
    if len(manifest['labels_sha256'])!=6471 or sum(counts)!=343205:raise RuntimeError('Unexpected raw TRAIN counts')
    statistics=dict(split='TRAIN',images=6471,raw_class_counts=counts,sampler_weights=[min(3.,math.sqrt(max(counts)/n)) for n in counts],
        train_manifest_sha256=TRAIN_SHA,label_hashes=manifest['labels_sha256'],validation_used=False,test_used=False,
        raw_vs_cached_counts='343205 raw YOLO rows; standard loader removes four duplicate rows, yielding 343201 GT')
    name='hraf_sampler_pretrained_x1536_b8_'+time.strftime('%Y%m%d_%H%M%S')
    snapshot=ROOT/'experiments'/name;out=ROOT/'runs'/name;snapshot.mkdir(parents=True,exist_ok=False);inventory={}
    def copy(p):
        relative=p.relative_to(ROOT);target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);inventory[str(relative)]=digest(target)
        if digest(p)!=inventory[str(relative)]:raise RuntimeError('Source changed during sealing')
    for pattern in ['*.py','*.txt','*.slurm','README_SAMPLER_FRESH.md']:
        for p in ROOT.glob(pattern):copy(p)
    for folder in ['ultralytics','tests']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':copy(p)
    copy(ROOT/'uncertainty_template.json')
    suite=json.loads(ORIGINAL_SUITE.read_text());suite.update(name=name,code=str(ROOT),outputs=dict(A=str(out)),
        experiment='fresh pretrained plus 50% small/rare-object crops, continuous Mosaic/MixUp',
        original_suite_sha256=digest(ORIGINAL_SUITE),reference_control_job=109242,
        sampling=dict(probability=.5,native_sizes=[768,1024],short_side_after_full_resize_lt=16,
            targeted_crop_fraction=.75,weight='sqrt(max TRAIN count/class count), clipped at3',
            resized_before_mosaic=True,enabled_epochs='1-75',final_image_fraction_not_guaranteed_with_mosaic=True),
        pretrained_not_finetuned=True,backbone_frozen=False,recipe=recipe('A',out),
        causal_dictionary='same initialization and memory behavior as sealed control A',
        augmentation='mosaic1 and mixup.4 throughout training, close_mosaic0, scale.5; user preference 2026-10-21',
        attribution_limit='versus historical control A, this adds crop exposure, small/class-balanced target selection and continuous Mosaic/MixUp; not a pure sampler ablation')
    control=Path('/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf-training-sweep/Code/runs/recipe_sweep/hraf_train_sweep_20261018_155235_A/comparison.json')
    matched=json.loads(control.read_text())
    suite['matched_control']=dict(job=109242,comparison=str(control),sha256=digest(control),
        full=matched['full'],full_crop_uncertainty=matched['full_crop_uncertainty'])
    for filename,value in [('suite.json',suite),('sampler_statistics.json',statistics)]:
        save_json(snapshot/filename,value);inventory[filename]=digest(snapshot/filename)
    (snapshot/'adapter.sha256').write_text(''.join(f'{sha}  {name}\n' for name,sha in sorted(inventory.items())))
    for p in snapshot.rglob('*'):
        if p.is_file():p.chmod(0o444)
    save_json(META,dict(name=name,snapshot=str(snapshot),output=str(out),job=None,submission='prepared',
        resources=dict(gpus=2,gpu_type='a100_7g.80gb',cpus=16,memory_gb=96,hours=24)))
    print('PREPARED',name,'TRAIN counts',counts,'weights',statistics['sampler_weights'],flush=True)


def submit_once():
    with (ROOT.parents[2]/'.slurm_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);meta=json.loads(META.read_text())
        if meta.get('job'):print('Already submitted',meta['job'],flush=True);return True
        active=subprocess.check_output(['squeue','--me','-h','-o','%i'],text=True).splitlines()
        if len(active)>=5:
            meta.update(submission='waiting_for_job_slot',waiting_updated=time.time(),active_job_ids=active)
            save_json(META,meta);print('WAITING FOR SLOT',len(active),'/5',flush=True);return False
        snapshot=Path(meta['snapshot'])
        subprocess.run(['sha256sum','--check','--quiet','adapter.sha256'],cwd=snapshot,check=True)
        logs=ROOT/'slurm_logs';logs.mkdir(exist_ok=True)
        # Stable per-run paths work before a job ID exists and have no old log
        # contents because each run name is unique.
        stdout=logs/(meta['name']+'.out');stderr=logs/(meta['name']+'.err')
        reply=subprocess.check_output(['sbatch','--parsable','--chdir='+str(snapshot),'--output='+str(stdout),
            '--error='+str(stderr),str(snapshot/'sampler_fresh.slurm'),str(snapshot),meta['output']],text=True).strip()
        job=int(reply.split(';')[0]);meta.update(job=job,submission='submitted',stdout=str(stdout),stderr=str(stderr))
        save_json(META,meta);print('SUBMITTED FRESH SAMPLER',job,flush=True);return True


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','wait-submit']);a=p.parse_args()
    if a.action=='prepare':prepare();return
    if a.action=='submit':
        if not submit_once():raise SystemExit(3)
        return
    watcher=ROOT/'run_metadata/sampler_fresh_watcher.json'
    with (ROOT/'run_metadata/sampler_fresh_watcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save_json(watcher,dict(pid=os.getpid(),started=time.time(),state='waiting',poll_seconds=30))
        try:
            while not submit_once():time.sleep(30)
            save_json(watcher,dict(pid=os.getpid(),state='submitted',finished=time.time()))
        except Exception as error:
            save_json(watcher,dict(pid=os.getpid(),state='failed',error=str(error)));raise


if __name__=='__main__':main()

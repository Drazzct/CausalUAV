"""Build and verify a mixed generic-pretrained initialization inside a Slurm allocation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from ultralytics.nn.tasks import WorldModel
from gelan_transfer import initialize
from region_common import digest,save_json
from run_hrcd1_experiment import assert_four_scale
from sweep_common import ROOT,INITIAL,INITIAL_SHA,recipe

WEIGHTS=Path('/home/buiminhquan/CausalUAV/.worktrees/uav-baseline-benchmark/benchmarks/uav_baselines/assets/weights/yolov9e/yolov9-e.pt')
PYDEPS=Path('/home/buiminhquan/CausalUAV/.worktrees/uav-baseline-benchmark/benchmarks/uav_baselines/assets/pydeps')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Build full model in the compute allocation')
    torch.set_num_threads(1);torch.manual_seed(0)
    out=a.output/'initialization';out.mkdir(parents=True,exist_ok=False)
    native=out/'official_backbone.pt';vendor=ROOT/'vendor/yolov9'
    # Reuse the existing baseline's optional author-code dependencies (IPython,
    # seaborn, etc.) only in this isolated extraction process. Detector training
    # keeps its original environment and local Ultralytics imports.
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(vendor),str(PYDEPS)]),YOLOv5_AUTOINSTALL='false')
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'export_official_gelan.py'),
        '--weights',str(WEIGHTS),'--output',str(native)],cwd=vendor,env=env,check=True)
    if digest(INITIAL)!=INITIAL_SHA:raise RuntimeError('Original World initialization changed')
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    if payload.get('epoch')!=-1 or payload.get('initialization_only') is not True:
        raise RuntimeError('Require generic pretrained initialization, never UAV-finetuned weights')
    original=payload.get('ema') or payload['model']
    model=WorldModel(recipe('A',a.output)['model'],nc=10,verbose=False)
    report=initialize(model,torch.load(native,map_location='cpu',weights_only=False),original)
    report.update(original_world_sha256=INITIAL_SHA,source_initialization_only=True)
    model.gelan_initialization_report=report;assert_four_scale(model)
    # Keep transferred tensors in FP32; FP16 serialization here would round pretrained weights again.
    checkpoint=out/'combined.pt'
    torch.save(dict(model=model.float(),ema=None,epoch=-1,initialization_only=True,
                    train_args=dict(task='detect',model=recipe('A',a.output)['model'])),checkpoint)
    save_json(out/'initialization_report.json',dict(**report,combined_sha256=digest(checkpoint)))
    print('GELAN-E INITIALIZATION VERIFIED',report['backbone_parity_max_errors'],
          'parameters',report['target_parameters'],'pretrained coverage',report['parameter_coverage'],flush=True)

if __name__=='__main__':main()

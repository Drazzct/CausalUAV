"""75-epoch fresh HRAF training with source-image balanced small-object crops."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import torch
from ultralytics import YOLOWorld
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import de_parallel
from train_recipe_sweep import SweepTrainer
from sweep_common import ROOT,INITIAL,INITIAL_SHA,recipe
from sampler_fresh_data import FreshSamplerDataset
from region_common import digest,save_json
from uncertainty_sweep import verify_snapshot


class SamplerFreshTrainer(SweepTrainer):
    def build_dataset(self,img_path,mode='train',batch=None):
        if mode!='train':return super().build_dataset(img_path,mode,batch)
        statistics=json.loads((ROOT/'sampler_statistics.json').read_text())
        dataset=FreshSamplerDataset(img_path=img_path,imgsz=self.args.imgsz,batch_size=batch,augment=True,
            hyp=self.args,rect=False,cache=None,single_cls=False,stride=32,pad=0.,prefix=colorstr('train: '),
            task='detect',classes=None,data=self.data,fraction=1.)
        dataset.class_weights=statistics['sampler_weights']
        return dataset


def preflight(out):
    payload=torch.load(INITIAL,map_location='cpu',weights_only=False)
    if payload.get('initialization_only') is not True or payload.get('epoch')!=-1:raise RuntimeError('Fresh initialization-only checkpoint required')
    del payload
    trainer=SamplerFreshTrainer(overrides=recipe('A',out,True));trainer._setup_train(1);trainer.epoch=0
    model=de_parallel(trainer.model)
    first=model.model[1].conv.weight
    if not first.requires_grad or trainer.args.freeze:raise RuntimeError('Fresh backbone was frozen')
    losses=[];dtypes=set()
    handle=model.model[1].conv.register_forward_hook(lambda m,a,b:dtypes.add(str(b.dtype)))
    for probability in (0.,1.,1.):
        trainer.train_loader.dataset.crop_probability=probability
        batch=next(iter(trainer.train_loader));batch=trainer.preprocess_batch(batch)
        trainer.model.train();trainer.optimizer.zero_grad(set_to_none=True)
        # Use the beginning-of-warmup rates, matching the actual recipe.
        for index,group in enumerate(trainer.optimizer.param_groups):group['lr']=trainer.args.warmup_bias_lr if index==0 else 0.
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,items=trainer.model(batch)
        loss.backward()
        if first.grad is None or not torch.isfinite(first.grad).all() or first.grad.abs().sum()==0:
            raise RuntimeError('Early backbone did not receive finite nonzero gradient')
        trainer.optimizer_step();losses.append([float(x) for x in items])
    handle.remove()
    if 'torch.bfloat16' not in dtypes or int(model.wiou_state.updates)!=3:raise RuntimeError('BF16/WIoU preflight failed')
    trainer.ema.ema.half().float();before={k:v.detach().cpu().clone() for k,v in trainer.ema.ema.state_dict().items()}
    trainer.loss_items=torch.zeros(3,device=trainer.device);trainer.loss=torch.zeros((),device=trainer.device)
    trainer.metrics,trainer.fitness=trainer.validate()
    for key,value in before.items():
        if not torch.equal(value,trainer.ema.ema.state_dict()[key].cpu()):raise RuntimeError('Validation mutated EMA state')
    del before
    report=dict(status='passed',initial_sha256=INITIAL_SHA,snapshot_seal=digest(ROOT/'adapter.sha256'),
        combined_initialization_sha256=digest(recipe('A',out)['pretrained']),
        recipe=recipe('A',out),transfer=trainer.transfer_report,finite_losses=losses,
        full_and_crop_updates_tested=True,early_backbone_gradients_nonzero=True,
        training_precision='BF16',full_validation=trainer.full_report,
        sampler_statistics_sha256=digest(ROOT/'sampler_statistics.json'))
    with tempfile.TemporaryDirectory(dir=trainer.save_dir,prefix='reload_probe_') as tmp:
        probe=Path(tmp)/'probe.pt';torch.save(dict(model=deepcopy(trainer.ema.ema).half(),train_args=recipe('A',out,True)),probe)
        reloaded=YOLOWorld(str(probe))
        if not hasattr(reloaded.model.model[1],'bn') or reloaded.model.model[-1].nl!=4:raise RuntimeError('Wrong saved four-scale model')
        spec=Path(tmp)/'source.json';save_json(spec,dict(checkpoint=str(probe),sha256=digest(probe)))
        del trainer,model,reloaded;gc.collect();torch.cuda.empty_cache()
        subprocess.run([sys.executable,'-B',str(ROOT/'export_class_logits.py'),'--code',str(out),'--split','val','--smoke',
            '--output-root',str(out/'preflight_export'),'--source-config',str(spec)],check=True)
        if not json.loads((out/'preflight_export_smoke/val/manifest.json').read_text()).get('smoke_passed'):
            raise RuntimeError('Saved full/crop export smoke failed')
    save_json(out/'preflight_report.json',report);print('FRESH SAMPLER GPU PREFLIGHT PASSED',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','train']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use Slurm')
    verify_snapshot(ROOT)
    if digest(INITIAL)!=INITIAL_SHA:raise RuntimeError('Pretrained source changed')
    if a.action=='preflight':preflight(a.output)
    else:
        r=json.loads((a.output/'preflight_report.json').read_text())
        if (r['status']!='passed' or r['recipe']!=recipe('A',a.output) or r['snapshot_seal']!=digest(ROOT/'adapter.sha256')
            or r['sampler_statistics_sha256']!=digest(ROOT/'sampler_statistics.json')
            or r['combined_initialization_sha256']!=digest(recipe('A',a.output)['pretrained'])):raise RuntimeError('Matching passing preflight required')
        SamplerFreshTrainer(overrides=recipe('A',a.output)).train()
    verify_snapshot(ROOT)


if __name__=='__main__':main()

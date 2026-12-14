"""Fresh HRAF training: BF16 convolutions, FP32 geometry and FP32 full-image AP."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import torch
import torch.distributed as dist
from ultralytics import YOLOWorld
from ultralytics.models.yolo.world.train import WorldTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.torch_utils import de_parallel
from ultralytics.utils.wiou_state import WIoUState
from region_common import digest, save_json
from uncertainty_sweep import verify_snapshot
from run_hrcd1_experiment import assert_four_scale
from sweep_common import ROOT, INITIAL, INITIAL_SHA, recipe, metrics_row


def initialize_dictionary(trainer):
    names=[name.split('/')[0] for name in trainer.data['names'].values()]
    model=de_parallel(trainer.model)
    model.set_classes(names,description_file=str(ROOT/'confounder.txt'),cache_clip_model=False)
    if trainer.ema is not None:
        trainer.ema.ema.set_classes(names,description_file=str(ROOT/'confounder.txt'),cache_clip_model=False)
        torch.testing.assert_close(model.confunder,trainer.ema.ema.confunder,rtol=0,atol=0)
    if not torch.isfinite(model.confunder).all() or model.confunder.shape[1]!=512:
        raise RuntimeError('Invalid causal dictionary')
    print('MATCHED TRAIN/EMA CAUSAL DICTIONARY',flush=True)


class FullFP32Validator(DetectionValidator):
    def init_metrics(self,backend):
        model=getattr(backend,'model',backend)
        assert_four_scale(model)
        if next(model.parameters()).dtype!=torch.float32 or self.args.half:
            raise RuntimeError('Full validation must be FP32')
        super().init_metrics(backend)

    def get_stats(self):
        result=super().get_stats()
        if (self.seen,int(self.nt_per_class.sum()))!=(548,38759):
            raise RuntimeError('Incomplete VisDrone validation')
        return result


class SweepTrainer(WorldTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        if weights is not None and getattr(weights, 'yaml', {}).get('gelan_e_backbone'):
            model = super().get_model(cfg, weights, verbose)
            assert_four_scale(model)
            report = model.gelan_initialization_report
            if report['status'] != 'passed' or not report['backbone_output_parity']:
                raise RuntimeError('Verified official GELAN initialization required')
            for key, value in weights.float().state_dict().items():
                if not torch.equal(model.state_dict()[key].cpu(), value.cpu()):
                    raise RuntimeError('Combined initialization transfer mismatch: '+key)
            model.wiou_state=WIoUState();model.fp32_loss_geometry=True
            if hasattr(model,'criterion'):del model.criterion
            self.transfer_report=report
            self.add_callback('on_pretrain_routine_end',initialize_dictionary)
            return model
        if weights is None or weights.model[-1].nl!=3:
            raise RuntimeError('Fresh initialization must use the original three-scale pretrained')
        model=super().get_model(cfg,weights,verbose)
        assert_four_scale(model)
        report=model.p2_transfer_report
        src,dst=weights.state_dict(),model.state_dict()
        for target,origin in report['transferred'].items():
            if not torch.equal(dst[target].cpu(),src[origin].to(dtype=dst[target].dtype).cpu()):
                raise RuntimeError(f'Incorrect pretrained transfer: {target}')
        if report['parameter_coverage']<.8:
            raise RuntimeError('Insufficient pretrained parameter transfer')
        model.wiou_state=WIoUState();model.fp32_loss_geometry=True
        if hasattr(model,'criterion'):del model.criterion
        self.transfer_report=report
        self.add_callback('on_pretrain_routine_end',initialize_dictionary)
        return model

    def _setup_train(self,world_size):
        # The base AMP check tests FP16 on a different YOLO model. Our actual
        # BF16 mode is checked with real HRAF forward/backward before training.
        self.args.amp=False
        try:super()._setup_train(world_size)
        finally:self.args.amp=True
        if not torch.cuda.is_bf16_supported():raise RuntimeError('Requires BF16-capable GPU')
        self.amp=True;self.amp_dtype=torch.bfloat16
        self.scaler=torch.amp.GradScaler('cuda',enabled=False)
        self.model.register_forward_hook(self.check_forward)
        print('SWEEP PRECISION: BF16 training, FP32 loss/geometry, FP32 full-image checkpoint AP',flush=True)

    def require_finite(self,value,context):
        flag=torch.isfinite(value.detach()).all().to(torch.int32)
        if dist.is_available() and dist.is_initialized():dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        if not bool(flag):
            save_json(self.save_dir/f'numerical_failure_rank{os.environ.get("RANK","0")}.json',
                      dict(epoch=getattr(self,'epoch',-1)+1,context=context,files=getattr(self,'batch_files',[])))
            raise RuntimeError('Nonfinite '+context+'; optimizer/EMA update aborted')

    def check_forward(self,module,inputs,output):
        if module.training and torch.is_grad_enabled():
            self.require_finite(torch.cat([output[0].reshape(-1),output[1].reshape(-1)]),'forward loss')

    def preprocess_batch(self,batch):
        self.batch_files=list(batch.get('im_file',[]))
        return super().preprocess_batch(batch)

    def optimizer_step(self):
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.)
        self.require_finite(norm,'gradient norm')
        self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
        if self.ema:self.ema.update(self.model)

    def validate(self):
        state=deepcopy(self.ema.ema.wiou_state.state_dict())
        if not all(torch.isfinite(x).all() for x in state.values()):raise RuntimeError('Invalid WIoU before validation')
        # Match the FP16 serialization of saved EMA weights, then evaluate in
        # FP32 on a copy. AutoBackend fusion cannot modify the training EMA.
        model=deepcopy(self.ema.ema).half().float().eval()
        if hasattr(model,'criterion'):del model.criterion
        args=deepcopy(self.args);args.half=False;args.device=str(self.device);args.batch=8
        args.plots=False;args.augment=False;args.save_json=False;args.save_txt=False
        validator=FullFP32Validator(dataloader=self.test_loader,save_dir=self.save_dir/'full_fp32',args=args)
        started=time.perf_counter()
        try:
            results=validator(model=model)
            for key,value in state.items():
                if not torch.equal(value,self.ema.ema.wiou_state.state_dict()[key]):raise RuntimeError('Validation mutated original WIoU')
                if not torch.equal(value,model.wiou_state.state_dict()[key]):raise RuntimeError('Validation updated WIoU')
            metrics={k:float(v) for k,v in results.items() if k!='fitness'}
            metrics['metrics/mAP75(B)']=float(validator.metrics.box.map75)
        finally:
            del model,validator;gc.collect()
        fitness=.5*metrics['metrics/mAP50(B)']+.5*metrics['metrics/mAP50-95(B)']
        if self.best_fitness is None or fitness>self.best_fitness:self.best_fitness=fitness
        metrics['train/wiou_mean']=float(self.ema.ema.wiou_state.mean)
        metrics['train/wiou_updates']=int(self.ema.ema.wiou_state.updates)
        self.full_report=dict(epoch=self.epoch+1,**metrics_row(metrics),fitness=fitness,
                             seconds=time.perf_counter()-started,images=548,objects=38759,
                             protocol=dict(imgsz=1536,conf=.20,iou=.50,max_det=300,half=False,full_image=True))
        save_json(self.save_dir/'full_validation'/f'epoch{self.epoch+1:03d}.json',self.full_report)
        print('FULL FP32 EPOCH',json.dumps(self.full_report),flush=True)
        return metrics,fitness

    def save_model(self):
        super().save_model()
        if self.best_fitness==self.fitness:
            save_json(self.wdir/'best_selection.json',dict(criterion='0.5*FULL_AP50+0.5*FULL_AP50_95',**self.full_report))
        if self.full_report['AP50']>getattr(self,'best_map50_value',-1.):
            self.best_map50_value=self.full_report['AP50']
            shutil.copyfile(self.last,self.wdir/'best_map50.pt')
            save_json(self.wdir/'best_map50.json',dict(criterion='FULL_AP50',**self.full_report))

    def final_eval(self):
        # Preserve complete optimizer/EMA checkpoints. The outer runner measures
        # saved checkpoints and fits their own uncertainty after DDP exits.
        print('TRAINING COMPLETE; saved best.pt and best_map50.pt for independent FP32 evaluation',flush=True)


def preflight(profile,output):
    verify_snapshot(ROOT)
    if digest(INITIAL)!=INITIAL_SHA:raise RuntimeError('Pretrained weights changed')
    initial=torch.load(INITIAL,map_location='cpu',weights_only=False)
    if initial.get('initialization_only') is not True or initial.get('epoch')!=-1:
        raise RuntimeError('Expected initialization-only checkpoint')
    del initial
    trainer=SweepTrainer(overrides=recipe(profile,output,True));trainer._setup_train(1);trainer.epoch=0
    dtypes=set()
    handle=de_parallel(trainer.model).model[0].conv.register_forward_hook(lambda m,a,b:dtypes.add(str(b.dtype)))
    losses=[]
    for i,batch in enumerate(trainer.train_loader):
        trainer.optimizer.zero_grad(set_to_none=True)
        for j,group in enumerate(trainer.optimizer.param_groups):
            group['lr']=trainer.args.warmup_bias_lr if j==0 else 0.
        batch=trainer.preprocess_batch(batch);trainer.model.train()
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,items=trainer.model(batch)
        loss.backward();trainer.optimizer_step();losses.append([float(x) for x in items])
        if i==2:break
    handle.remove()
    if 'torch.bfloat16' not in dtypes or int(de_parallel(trainer.model).wiou_state.updates)!=3:
        raise RuntimeError('Actual BF16/WIoU training preflight did not run')
    trainer.ema.ema.half().float()
    before={k:v.detach().cpu().clone() for k,v in trainer.ema.ema.state_dict().items()}
    trainer.loss_items=torch.zeros(3,device=trainer.device);trainer.loss=torch.zeros((),device=trainer.device)
    metrics,fitness=trainer.validate()
    if not all(torch.equal(v,trainer.ema.ema.state_dict()[k].cpu()) for k,v in before.items()):
        raise RuntimeError('FP32 validation changed EMA state')
    del before
    report=dict(status='passed',initial_sha256=INITIAL_SHA,snapshot_seal=digest(ROOT/'adapter.sha256'),
                profile=profile,recipe=recipe(profile,output),transfer=trainer.transfer_report,
                finite_losses=losses,actual_convolution_dtypes=sorted(dtypes),ema_unchanged=True,
                saved_checkpoint_reload=True,training_precision='BF16',full_validation=trainer.full_report,
                peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
    with tempfile.TemporaryDirectory(dir=trainer.save_dir,prefix='reload_probe_') as temporary:
        probe=Path(temporary)/'probe.pt'
        torch.save(dict(model=deepcopy(trainer.ema.ema).half(),train_args=recipe(profile,output,True)),probe)
        reloaded=YOLOWorld(str(probe));assert_four_scale(reloaded.model)
        if not hasattr(reloaded.model.model[0],'bn'):raise RuntimeError('Saved training weights were fused')
        if not torch.isfinite(reloaded.model.wiou_state.mean):raise RuntimeError('Invalid saved WIoU state')
        spec=Path(temporary)/'source.json'
        save_json(spec,dict(checkpoint=str(probe),sha256=digest(probe)))
        del reloaded,trainer;gc.collect();torch.cuda.empty_cache()
        subprocess.run([sys.executable,'-u',str(ROOT/'export_class_logits.py'),'--code',str(output),
                        '--split','val','--smoke','--output-root',str(Path(output)/'preflight_export'),
                        '--source-config',str(spec)],check=True)
        smoke=json.loads((Path(output)/'preflight_export_smoke/val/manifest.json').read_text())
        if not smoke.get('smoke_passed'):raise RuntimeError('Full/crop raw-logit export smoke failed')
        report['raw_logit_full_crop_smoke']=dict(images=smoke['images'],crop_count=smoke['crop_count'],
                                                 nms_parity_audits=smoke['nms_parity_audits'])
    save_json(Path(output)/'preflight_report.json',report)
    print('SWEEP GPU PREFLIGHT PASSED',profile,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','train']);parser.add_argument('--profile',choices=list('ABCDE'),required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use the sweep Slurm runner')
    verify_snapshot(ROOT)
    if digest(INITIAL)!=INITIAL_SHA:raise RuntimeError('Pretrained checkpoint changed')
    if args.action=='preflight':preflight(args.profile,args.output)
    else:
        report=json.loads((args.output/'preflight_report.json').read_text())
        if (report['status']!='passed' or report['initial_sha256']!=INITIAL_SHA or report['profile']!=args.profile
                or report['snapshot_seal']!=digest(ROOT/'adapter.sha256') or report['recipe']!=recipe(args.profile,args.output)):
            raise RuntimeError('Exact passing preflight required')
        SweepTrainer(overrides=recipe(args.profile,args.output)).train()
    verify_snapshot(ROOT)


if __name__=='__main__':main()

"""Frozen GPU export of full/crop proposals plus their ten exact head logits."""
import argparse
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLOWorld
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.augment import LetterBox
from region_common import digest,save_json,NAMES
from uncertainty_sweep import verify_snapshot
from validate_sliced_hraf import tiles,restore_crop,merge_predictions
from pre_nms_logits import RawClassLogits,nms_with_logits

ROOT=Path(__file__).resolve().parent


class SmokeComplete(Exception):pass


def main():
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--split',choices=['train','val'],required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--output-root',type=Path);p.add_argument('--source-config',type=Path);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use Slurm GPU')
    seal=verify_snapshot(ROOT);spec=json.loads((a.source_config or ROOT/'source.json').read_text())
    if digest(spec['checkpoint'])!=spec['sha256']:raise RuntimeError('Changed detector checkpoint')
    torch.set_num_threads(1);cv2.setNumThreads(0)
    root=a.output_root or a.code/'runs'/('prenms_export_'+os.environ['SLURM_JOB_ID'])
    if a.smoke:root=root.with_name(root.name+'_smoke')
    out=root/a.split;out.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,split=a.split,smoke=a.smoke,source_sha256=spec['sha256'],seal=seal,
        images=0,instances=0,labels_sha256={},crop_count=0,nms_parity_audits=0,
        format='candidates Nx6 plus candidate_logits Nx10 aligned rows',
        protocol=dict(imgsz=1536,crop=768,tile_imgsz=1536,tile_batch=4,overlap=.2,
            conf=.20,iou=.50,max_det=300,half=False,multi_label=True,classes=10,
            raw_logits='WorldDetect pre-sigmoid, before confidence threshold and NMS',
            proposal_pool='unchanged post-NMS survivors; dropped anchors are not recovered'))
    save_json(out/'manifest.json',report);seen=set();captures=[];started=time.perf_counter()
    temporary=out/'predictions.partial.jsonl';final=out/'predictions.jsonl'
    with temporary.open('w') as stream:
        class Export(DetectionValidator):
            def init_metrics(self,backend):
                super().init_metrics(backend);self.crop_backend=backend
                if [self.names[i] for i in range(10)]!=list(NAMES.values()):raise RuntimeError('Class channel order mismatch')
                report['class_names']=[self.names[i] for i in range(10)]
                model=backend.model;head=model.model[-1]
                if (head.__class__.__name__!='WorldDetect' or head.nl!=4 or head.nc!=10
                        or model.stride.tolist()!=[4,8,16,32]):raise RuntimeError('Wrong HRAF detector')
                self.capture=RawClassLogits(head);captures.append(self.capture);self.audit_crop=False

            def postprocess(self,raw):
                decoded,logits=self.capture.take(raw)
                audit=self.batch_i==0
                result=nms_with_logits(decoded,logits,audit=audit)
                report['nms_parity_audits']+=int(audit)
                return result

            def crop_predict(self,path):
                image=cv2.imread(path)
                if image is None:raise FileNotFoundError(path)
                h,w=image.shape[:2];coords=tiles(h,w,768,.2)
                letterbox=LetterBox((1536,1536),auto=False,scaleup=True);outputs=[]
                for offset in range(0,len(coords),4):
                    group=coords[offset:offset+4];crops=[image[y:y1,x:x1] for x,y,x1,y1 in group]
                    padded=np.stack([letterbox(image=c) for c in crops])
                    tensor=torch.from_numpy(np.ascontiguousarray(padded[...,::-1].transpose(0,3,1,2))).to(self.device).float()/255
                    raw=self.crop_backend(tensor);decoded,logits=self.capture.take(raw)
                    audit=not self.audit_crop
                    preds=nms_with_logits(decoded,logits,audit=audit)
                    self.audit_crop=True;report['nms_parity_audits']+=int(audit)
                    for pred,crop,(x,y,x1,y1) in zip(preds,crops,group):
                        pred=restore_crop(pred,tensor.shape[2:],crop.shape[:2],(x,y))
                        keep=torch.ones(len(pred),dtype=torch.bool,device=pred.device)
                        if x>0:keep&=pred[:,0]>x+2
                        if y>0:keep&=pred[:,1]>y+2
                        if x1<w:keep&=pred[:,2]<x1-2
                        if y1<h:keep&=pred[:,3]<y1-2
                        outputs.append(pred[keep])
                    report['crop_count']+=len(group)
                return torch.cat(outputs,0)

            def update_metrics(self,preds,batch):
                for i,pred in enumerate(preds):
                    path=str(batch['im_file'][i])
                    if f'/VisDrone2019-DET-{a.split}/images/' not in path or path in seen:raise RuntimeError('Wrong split or duplicate image')
                    seen.add(path);pb=self._prepare_batch(i,batch)
                    full=DetectionValidator._prepare_pred(self,pred,pb)
                    candidate=torch.cat([full,self.crop_predict(path)],0)
                    logits=candidate[:,6:].cpu();candidate=candidate[:,:6].cpu();full=full[:,:6].cpu()
                    if logits.shape!=(len(candidate),10):raise RuntimeError('Logit alignment lost')
                    record=dict(image=path,shape=list(pb['ori_shape']),gt_boxes=pb['bbox'].cpu().tolist(),
                        gt_classes=pb['cls'].cpu().tolist(),full=full.tolist(),candidates=candidate.tolist(),
                        candidate_logits=logits.tolist(),merged=merge_predictions(candidate,.50,300).tolist())
                    stream.write(json.dumps(record,allow_nan=False)+'\n')
                    label=Path(path).parent.parent/'labels'/(Path(path).stem+'.txt')
                    report['labels_sha256'][str(label)]=digest(label)
                    report['images']+=1;report['instances']+=len(record['gt_classes'])
                    if report['images']%100==0:
                        stream.flush();save_json(out/'manifest.json',report)
                        print('PRENMS EXPORT',a.split,report['images'],'/',6471 if a.split=='train' else 548,flush=True)
                if a.smoke:raise SmokeComplete()

            def get_stats(self):return {}
            def print_results(self):pass
            def finalize_metrics(self,*args,**kwargs):pass

        try:
            model=YOLOWorld(spec['checkpoint'])
            model.val(data=str(ROOT/'ultralytics/data/VisDrone.yaml'),split=a.split,device=0,imgsz=1536,batch=8,
                conf=.20,iou=.50,max_det=300,half=False,workers=8,augment=False,plots=False,verbose=False,
                validator=Export,project=str(out),name='export',exist_ok=False)
        except SmokeComplete:
            if not a.smoke:raise
        finally:
            for capture in captures:capture.close()
    if a.smoke:
        if not 0<report['images']<=8 or report['nms_parity_audits']<2:raise RuntimeError('GPU smoke did not cover full and crop NMS')
        report['smoke_passed']=True
    elif (report['images'],report['instances'])!=((6471,343201) if a.split=='train' else (548,38759)):
        raise RuntimeError('Incomplete detector export')
    if digest(spec['checkpoint'])!=spec['sha256']:raise RuntimeError('Checkpoint changed during export')
    verify_snapshot(ROOT);temporary.rename(final)
    report.update(complete=not a.smoke,cache=str(final),cache_sha256=digest(final),seconds=time.perf_counter()-started)
    save_json(out/'manifest.json',report)
    print('PRENMS EXPORT COMPLETE',out/'manifest.json',flush=True)


if __name__=='__main__':main()

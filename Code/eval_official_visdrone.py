"""Export locked caches to native VisDrone format and audit evaluator parity."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from pipeline69 import Pipeline69,read_cache
from region_common import digest,save_json,local_ap


def native_rows(pred):
    p=torch.as_tensor(pred,dtype=torch.float32).reshape(-1,6).cpu().numpy()
    if not np.isfinite(p).all() or (p[:,2:4]<p[:,:2]).any():raise RuntimeError('Invalid native predictions')
    if len(p) and ((p[:,5]<0).any() or (p[:,5]>9).any() or (p[:,5]!=np.floor(p[:,5])).any()):
        raise RuntimeError('Class mapping changed')
    # Toolkit truncates detections to maxDets before per-class filtering.
    # Preserve all predictions, sorted by descending score with stable ties.
    p=p[np.argsort(-p[:,4],kind='stable')]
    return np.column_stack([p[:,:2],p[:,2:4]-p[:,:2],p[:,4],p[:,5]+1,
                            np.full((len(p),2),-1)])


def export(cfg):
    torch.set_num_threads(1)
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    report=dict(complete=False,phase='export',cases={},dataset=cfg['dataset'],
        toolkit_commit=cfg['toolkit_commit'],toolkit_source='https://github.com/VisDrone/VisDrone2018-DET-toolkit',
        detector_retrained=False,calibration_refitted=False,gpu_used=False,
        source_conf=.2,source_per_view_max_det=300,source_fusion_max_det=1000,
        annotations_sha256=cfg['annotations_sha256'])
    save_json(out/'export_report.json',report)
    for case in cfg['cases']:
        started=time.perf_counter();bundle=json.loads(Path(case['bundle']).read_text())
        if digest(case['bundle'])!=case['bundle_sha256']:raise RuntimeError('Locked pipeline changed')
        pipeline=Pipeline69.from_bundle(case['bundle']);records=read_cache(bundle['config'],'val')
        target=out/case['name'];target.mkdir(exist_ok=False)
        predictions=[];count=0;files={}
        for i,row in enumerate(records,1):
            pred=pipeline.predict_candidates(row['candidates'],row['candidate_logits'],len(row['full']),row['shape'])
            native=native_rows(pred)
            path=target/(Path(row['image']).stem+'.txt')
            if not len(native):raise RuntimeError('Empty prediction file needs an explicit native-toolkit handling test')
            np.savetxt(path,native,delimiter=',',fmt=['%.10f']*5+['%d','%d','%d'])
            files[path.name]=digest(path);count+=len(pred)
            predictions.append(dict(gt_boxes=row['gt_boxes'],gt_classes=row['gt_classes'],merged=pred.tolist()))
            if i%100==0:print('EXPORT',case['name'],i,'/548',flush=True)
        parity=local_ap(predictions)
        expected=case['expected_local']
        for key in ['AP50','AP75','AP50_95']:
            if abs(parity[key]-expected[key])>1e-8:raise RuntimeError('Local reference was not reproduced: '+key)
        report['cases'][case['name']]=dict(complete=True,images=len(records),detections=count,local=parity,
            expected_local=expected,prediction_files_sha256=files,seconds=time.perf_counter()-started,
            local_parity_passed=True,conversion='xyxy -> native xywh; class0..9 ->1..10; no box rounding or score changes')
        save_json(out/'export_report.json',report)
        print('LOCAL PARITY',case['name'],json.dumps(parity),flush=True)
    for path,expected in cfg['annotations_sha256'].items():
        if digest(path)!=expected:raise RuntimeError('Native annotation changed')
    report.update(complete=True,phase='ready_for_matlab');save_json(out/'export_report.json',report)


def summarize(cfg):
    out=Path(cfg['output']);exported=json.loads((out/'export_report.json').read_text())
    official=json.loads((out/'toolkit_results.json').read_text())
    if not exported['complete'] or not official['complete']:raise RuntimeError('Incomplete evaluation')
    result=dict(complete=True,toolkit_commit=cfg['toolkit_commit'],
        toolkit='Unmodified official saveAnnoRes/calcAccuracy/evalRes/VOCap',
        source_conf=.2,source_fusion_max_det=1000,official_max_det=500,cases={},
        notes=['Same frozen predictions and calibrators; only evaluation protocol changes.',
               'Official native annotations retain ignored regions and score0/others semantics.',
               'Source threshold .20 is retained; this run does not regenerate low-score candidates.',
               'Pinned official calcAccuracy builds evalClass with repeated image-present class IDs; stock aggregates follow that code.',
               'An output-only instrumented copy additionally exposes per-class arrays and unique-class macro aggregates; it does not alter matching or AP computation.'])
    for case in cfg['cases']:
        name=case['name'];m=official['cases'][name];values=exported['cases'][name]['local']
        result['cases'][name]=dict(local_percent={k:100*values[k] for k in ['AP50','AP75','AP50_95']},
            official_percent=m['stock'],official_unique_class_macro_percent=m['macro'],
            per_class_AP_percent=m['per_class'],retained_counts=m['counts'])
    if len(cfg['cases'])==2:
        a,b=[case['name'] for case in cfg['cases']]
        result['sampler_minus_baseline_pp']={
            protocol:{key:result['cases'][b][protocol][key]-result['cases'][a][protocol][key]
                for key in ['AP50','AP75','AP50_95']}
            for protocol in ['local_percent','official_percent','official_unique_class_macro_percent']}
    for path,expected in cfg['annotations_sha256'].items():
        if digest(path)!=expected:raise RuntimeError('Native annotations changed')
    save_json(out/'comparison.json',result);print('FINAL OFFICIAL COMPARISON',json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['export','summarize']);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());export(cfg) if a.action=='export' else summarize(cfg)


if __name__=='__main__':main()

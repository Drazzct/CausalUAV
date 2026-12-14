"""Show deferred queue status, then full-image training AP and final crop/calibration AP."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');a=p.parse_args()
    meta=json.loads((ROOT/'run_metadata/gelan_latest.json').read_text());out=Path(meta['output'])
    job=meta.get('job');state=meta['submission']
    plan=json.loads(Path(meta['queue_plan']).read_text())
    entry=next((e for e in plan['tasks'] if e['id']==meta['queue_id']),{})
    job=entry.get('job_id') or job;state=entry.get('status',state)
    print('Run:',meta['name']);print('Job:',job or 'chưa cấp ID (hàng đợi nội bộ)','| State:',state)
    print('GELAN-E COCO pretrained + causal/HRAF/P2-P5 + original sampler; VisDrone.')
    print('75 epochs | 1536 | batch8 | nbs64 | 2 A10080 | AdamW .001 | BF16 train, FP32 AP.')
    print('Mosaic1.0 + MixUp0.4 throughout; close_mosaic=0. Ultralytics local evaluator.')
    print('Log:',meta['stderr'])
    for relative in ['initialization/initialization_report.json','preflight_report.json']:
        path=out/relative
        if path.exists():print(relative,':',json.loads(path.read_text())['status'])
    path=out/'detector/results.csv'
    if path.exists():
        with path.open() as f:rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
        print('Epoch | Full AP50 | Full AP75 | Full AP50-95')
        for r in rows if a.all else rows[-10:]:
            print(r['epoch'],*[f"{100*float(r[k]):.3f}%" for k in ['metrics/mAP50(B)','metrics/mAP75(B)','metrics/mAP50-95(B)']])
    else:print('Chưa có epoch hoàn tất.')
    for name in ['best_map50','best_selection']:
        path=out/'detector/weights'/(name+'.json')
        if path.exists():
            r=json.loads(path.read_text());print(name,{k:r[k] for k in ['epoch','AP50','AP75','AP50_95']})
    path=out/'comparison.json'
    if path.exists():
        r=json.loads(path.read_text())
        for phase in ['full','full_crop','full_crop_uncertainty']:
            print(phase,*[f'{100*r[phase][k]:.3f}%' for k in ['AP50','AP75','AP50_95']])
    path=out/'failed.json'
    if path.exists():print('FAILED:',json.loads(path.read_text()))

if __name__=='__main__':main()

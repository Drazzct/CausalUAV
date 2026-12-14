"""Unified cached/GPU-export -> train calibration -> train-select -> val pipeline."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import torch
from region_common import digest,save_json,local_ap,NAMES as CLASS_NAMES
from uncertainty_sweep import verify_snapshot
from uncertainty_features import NAMES,partition,extract
from uncertainty_calibrator import Calibrator,predict
from class_logit_calibration import LOGIT_NAMES,ClassCalibrator,class_features,predict_classes
from pipeline69_policy import checked_policy,apply_pipeline,stop_after_gain

ROOT=Path(__file__).resolve().parent


def read_config(path):
    cfg=json.loads(Path(path).read_text())
    if cfg['schema']!=1:raise ValueError('Unsupported configuration schema')
    cfg['reference_policy']=checked_policy(cfg['reference_policy'])
    search=cfg['search']
    if not 0<search['max_rounds']<=len(search['rounds']) or search['min_delta_pp']<=0:raise ValueError('Invalid search budget')
    if not search['validation_used_for_stopping_and_promotion'] or search['independent_test']:raise ValueError('Development validation feedback must be recorded')
    for row in search['rounds']:
        for change in row['changes']:checked_policy({**cfg['reference_policy'],**change})
    c=cfg['calibration']
    if not 1<=c['epochs']<=100 or c['batch']<=0 or not 0<c['lr0']<1 or not 0<c['lrf']<=1:raise ValueError('Invalid calibration parameters')
    d=cfg.get('diagnostics',{})
    if d.get('enabled'):
        if (not d['splits'] or len(set(d['splits']))!=len(d['splits'])
                or set(d['splits'])-{'train_tune','val'}
                or not 0<d['near_iou']<d['match_iou']<=1 or not 0<d['fp_ignore_ioa']<=1):
            raise ValueError('Invalid diagnostic protocol')
    return cfg


def read_cache(cfg,split,check_labels=False):
    item=cfg['cache'][split];path=Path(item['manifest'])
    if digest(path)!=item['manifest_sha256']:raise RuntimeError('Cache manifest changed')
    m=json.loads(path.read_text())
    if (not m['complete'] or m.get('smoke',False) or m['split']!=split or m['source_sha256']!=cfg['detector']['sha256']
            or m['cache_sha256']!=item['cache_sha256'] or digest(item['cache'])!=item['cache_sha256']
            or m['class_names']!=list(CLASS_NAMES.values())):raise RuntimeError('Wrong cache or detector source')
    rows=[json.loads(line) for line in Path(item['cache']).open()]
    expected=(6471,343201) if split=='train' else (548,38759)
    if (len(rows),sum(len(r['gt_classes']) for r in rows))!=expected or len({r['image'] for r in rows})!=len(rows):raise RuntimeError('Incomplete cache')
    for r in rows:
        if f'/VisDrone2019-DET-{split}/images/' not in r['image'] or len(r['candidate_logits'])!=len(r['candidates']):raise RuntimeError('Wrong split or logit alignment')
        if check_labels:
            label=Path(r['image']).parent.parent/'labels'/(Path(r['image']).stem+'.txt')
            if digest(label)!=m['labels_sha256'][str(label)]:raise RuntimeError('Training annotations changed')
    return rows


def load_models(cfg):
    if digest(cfg['detector']['checkpoint'])!=cfg['detector']['sha256']:raise RuntimeError('Detector checkpoint changed')
    states={};models={}
    for kind,spec in cfg['models'].items():
        if digest(spec['path'])!=spec['sha256']:raise RuntimeError('Calibration model changed')
        state=torch.load(spec['path'],map_location='cpu',weights_only=True)
        names=NAMES if kind=='foreground_quality' else LOGIT_NAMES
        if state['source_sha256']!=cfg['detector']['sha256'] or state['features']!=names:raise RuntimeError('Calibration does not belong to this detector')
        model=Calibrator(len(NAMES)) if kind=='foreground_quality' else ClassCalibrator()
        model.load_state_dict(state['state_dict']);model.eval();states[kind]=state;models[kind]=model
    if set(models)!={'foreground_quality','class_logits'}:raise RuntimeError('Both calibrators are required')
    return models,states


class Pipeline69:
    """Same inference implementation for train tuning, validation and deployment.

    Accepts aligned full+crop candidate boxes and pre-NMS logits, without labels.
    """
    def __init__(self,cfg,policy=None):
        self.cfg=cfg;self.models,self.states=load_models(cfg)
        self.policy=checked_policy(policy or cfg['reference_policy'])

    @classmethod
    def from_bundle(cls,path):
        bundle=json.loads(Path(path).read_text())
        if bundle['status']!='complete':raise RuntimeError('Incomplete inference bundle')
        return cls(bundle['config'],bundle['policy'])

    def prepare(self,candidates,logits,n_full,shape):
        features,_,scores=extract(candidates,n_full,shape,self.cfg['feature_recipe'])
        f=self.states['foreground_quality'];c=self.states['class_logits']
        estimates=predict(self.models['foreground_quality'],features,f['mean'],f['scale'])
        probabilities=predict_classes(self.models['class_logits'],class_features(features,logits,True),c['mean'],c['scale'])
        return dict(pred=candidates,n_full=n_full,shape=shape,base_scores=scores,estimates=estimates,class_probabilities=probabilities,raw_logits=logits)

    def predict_candidates(self,candidates,logits,n_full,shape):
        return apply_pipeline(**self.prepare(candidates,logits,n_full,shape),policy=self.policy)


def prepare_records(records,pipeline):
    prepared=[]
    for i,r in enumerate(records,1):
        im=pipeline.prepare(r['candidates'],r['candidate_logits'],len(r['full']),r['shape'])
        prepared.append(dict(prediction=im,gt_boxes=r['gt_boxes'],gt_classes=r['gt_classes'],image=r['image']))
        if i%500==0:print('PIPELINE FEATURES',i,'/',len(records),flush=True)
    return prepared


def metrics(prepared,policy):
    records=[]
    for im in prepared:
        pred=apply_pipeline(**im['prediction'],policy=policy)
        records.append(dict(gt_boxes=im['gt_boxes'],gt_classes=im['gt_classes'],merged=pred.tolist()))
    expected=(len(records),sum(len(r['gt_classes']) for r in records))
    return local_ap(records,expected=expected)


def bundle(cfg,policy,metric,out,reason):
    # Small model weights live next to the bundle; the detector is referenced by SHA.
    assets=out/'artifacts';assets.mkdir(exist_ok=True);config=json.loads(json.dumps(cfg))
    for kind,spec in cfg['models'].items():
        target=assets/(kind+'.pt')
        if not target.exists():shutil.copyfile(spec['path'],target)
        if digest(target)!=spec['sha256']:raise RuntimeError('Bundle model hash mismatch')
        config['models'][kind]={**spec,'path':str(target.resolve())}
    save_json(out/'best_bundle.json',dict(status='complete',config=config,policy=policy,validation_metrics=metric,
        stop_reason=reason,model_fitting_split='train_fit_groups',candidate_selection_split='train_tune_groups',
        validation_used_for_stopping_and_promotion=True,independent_test=False))


def evaluate_locked(out,round_index):
    path=out/f'round_{round_index:02d}'/'locked.json';lock=json.loads(path.read_text())
    if (not lock['complete'] or lock['selection_split']!='train_tune_groups'
            or digest(path)!=path.with_suffix('.sha256').read_text().strip()
            or digest(path.parent/'train_selection.json')!=lock['train_report_sha256']):raise RuntimeError('Candidate lock changed')
    if digest(out/'effective_config.json')!=lock['effective_config_sha256']:raise RuntimeError('Effective config changed')
    if lock.get('train_audit_sha256') and digest(path.parent/'reassignment_train_audit.json')!=lock['train_audit_sha256']:
        raise RuntimeError('Locked train reassignment audit changed')
    cfg=read_config(out/'effective_config.json');pipeline=Pipeline69(cfg)
    prepared=prepare_records(read_cache(cfg,'val'),pipeline)
    reference=metrics(prepared,cfg['reference_policy'])
    candidate=metrics(prepared,lock['policy'])
    if lock['policy'].get('reassignment') is not None:
        from class_reassignment import audit_selected
        save_json(path.parent/'reassignment_val_audit.json',audit_selected(prepared,lock['policy']))
    # Strict comparison applies to this declared reference, not arbitrary future detectors.
    if cfg.get('expected_reference'):
        for key,value in cfg['expected_reference'].items():
            if abs(reference[key]-value)>1e-6:raise RuntimeError(f'Declared reference mismatch: {key}: {reference[key]} vs {value}')
    result=dict(complete=True,locked_sha256=digest(path),reference=reference,candidate=candidate,
        policy=lock['policy'],delta_AP50_pp=100*(candidate['AP50']-reference['AP50']),
        validation_used_for_stopping_and_promotion=True,independent_test=False)
    save_json(path.parent/'validation.json',result)
    print('PIPELINE VAL',json.dumps(result),flush=True)


def run_search(cfg,out):
    pipeline=Pipeline69(cfg)
    train=read_cache(cfg,'train');train=[r for r in train if partition(r['image'])=='tune']
    if len(train)!=2098:raise RuntimeError('Changed train tuning groups')
    prepared=prepare_records(train,pipeline);center=cfg['reference_policy']
    reference_train=metrics(prepared,center);best_train=reference_train
    incumbent_policy=center;incumbent_train=best_train;incumbent_val=None
    save_json(out/'reference_train.json',reference_train)
    progress=dict(complete=False,rounds=[],stop_reason=None,validation_used_for_stopping_and_promotion=True,independent_test=False)
    with (out/'results.csv').open('w') as stream:
        fields=['round','name','AP50','AP75','AP50_95','delta_AP50_pp','improved','policy']
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for index,stage in enumerate(cfg['search']['rounds'][:cfg['search']['max_rounds']],1):
            dest=out/f'round_{index:02d}';dest.mkdir()
            candidates=[dict(policy=center,metrics=best_train)]
            save_json(dest/'protocol.json',dict(stage=stage,center=center,selection_split='train_tune_groups',
                declared_before_validation=True,model_fitting_split='train_fit_groups'))
            for change in stage['changes']:
                policy=checked_policy({**center,**change});value=metrics(prepared,policy)
                row=dict(policy=policy,metrics=value);candidates.append(row)
                save_json(dest/'train_progress.json',candidates)
                print('PIPELINE TRAIN TRIAL',index,policy,json.dumps(value),flush=True)
            pool=candidates[1:] if stage.get('evaluate_nonidentity_control',False) else candidates
            selected=max(pool,key=lambda r:(r['metrics']['AP50'],.5*r['metrics']['AP50']+.5*r['metrics']['AP50_95']))
            center=selected['policy'];best_train=selected['metrics']
            save_json(dest/'train_selection.json',dict(complete=True,candidates=candidates,selected=selected,
                evaluated_nonidentity_control=stage.get('evaluate_nonidentity_control',False),
                train_better_than_reference=best_train['AP50']>reference_train['AP50']))
            if center.get('reassignment') is not None:
                from class_reassignment import audit_selected
                save_json(dest/'reassignment_train_audit.json',audit_selected(prepared,center))
            locked=dict(complete=True,policy=center,train_metrics=best_train,selection_split='train_tune_groups',
                effective_config_sha256=digest(out/'effective_config.json'),train_report_sha256=digest(dest/'train_selection.json'))
            if (dest/'reassignment_train_audit.json').exists():
                locked['train_audit_sha256']=digest(dest/'reassignment_train_audit.json')
            save_json(dest/'locked.json',locked);(dest/'locked.sha256').write_text(digest(dest/'locked.json')+'\n')
            subprocess.run([sys.executable,str(ROOT/'pipeline69.py'),'evaluate','--output',str(out),'--round',str(index)],check=True)
            result=json.loads((dest/'validation.json').read_text())
            if result['locked_sha256']!=digest(dest/'locked.json'):raise RuntimeError('Wrong validation result')
            stopping_reference=max([result['reference'],cfg.get('previous_reference') or result['reference']],key=lambda r:r['AP50'])
            improved=stop_after_gain(result['candidate'],stopping_reference,cfg['search']['min_delta_pp'])
            result['delta_incumbent_AP50_pp']=100*(result['candidate']['AP50']-stopping_reference['AP50'])
            progress['rounds'].append(dict(index=index,name=stage['name'],**result,improved=improved))
            writer.writerow(dict(round=index,name=stage['name'],**{k:result['candidate'][k] for k in ['AP50','AP75','AP50_95']},
                delta_AP50_pp=result['delta_AP50_pp'],improved=improved,policy=json.dumps(center,sort_keys=True)))
            stream.flush();save_json(out/'summary.json',progress)
            # Parameter development follows the best measured val incumbent.
            # Per-round candidates are still locked using train before val.
            if incumbent_val is None:incumbent_val=result['reference']
            if (result['candidate']['AP50'],result['candidate']['AP50_95'])>(incumbent_val['AP50'],incumbent_val['AP50_95']):
                incumbent_policy=center;incumbent_train=best_train;incumbent_val=result['candidate']
            center=incumbent_policy;best_train=incumbent_train
            if improved and cfg['search']['stop_on_first_gain']:
                progress['stop_reason']='first_validation_improvement';break
        else:progress['stop_reason']='declared_search_exhausted'
    reference=progress['rounds'][0]['reference']
    options=[dict(policy=cfg['reference_policy'],metrics=reference)]+[dict(policy=r['policy'],metrics=r['candidate']) for r in progress['rounds']]
    if cfg.get('previous_reference') and cfg.get('previous_models'):
        options.append(dict(policy=cfg['reference_policy'],metrics=cfg['previous_reference'],previous_models=True))
    best=max(options,key=lambda r:(r['metrics']['AP50'],.5*r['metrics']['AP50']+.5*r['metrics']['AP50_95']))
    bundle_cfg={**cfg,'models':cfg['previous_models']} if best.get('previous_models') else cfg
    bundle(bundle_cfg,best['policy'],best['metrics'],out,progress['stop_reason'])
    progress.update(complete=True,best=best,bundle=str(out/'best_bundle.json'))
    save_json(out/'summary.json',progress);print('PIPELINE COMPLETE',json.dumps(progress),flush=True)


def run(args):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use submit to run on convergence')
    torch.set_num_threads(1);verify_snapshot(ROOT);cfg=read_config(args.config)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    save_json(out/'requested_config.json',cfg)
    if args.refresh_cache:
        source=out/'source.json';save_json(source,dict(checkpoint=cfg['detector']['checkpoint'],sha256=cfg['detector']['sha256']))
        for split in ['train','val']:
            subprocess.run([sys.executable,str(ROOT/'export_class_logits.py'),'--code',str(out),'--split',split,
                '--output-root',str(out/'cache'),'--source-config',str(source)],check=True)
            p=out/'cache'/split/'manifest.json';m=json.loads(p.read_text())
            cfg['cache'][split]=dict(manifest=str(p),manifest_sha256=digest(p),cache=m['cache'],cache_sha256=m['cache_sha256'])
    if args.refit:
        from pipeline69_fit import fit_calibrators
        if cfg.get('expected_reference'):
            load_models(cfg)
            cfg['previous_models']=cfg['models']
        cfg['models']=fit_calibrators(read_cache(cfg,'train',check_labels=True),cfg,out/'fit')
        # New fitted weights get a freshly measured control; the old result is kept for comparison.
        cfg['previous_reference']=cfg.pop('expected_reference',None)
    save_json(out/'effective_config.json',cfg)
    run_search(cfg,out)
    if cfg.get('diagnostics',{}).get('enabled'):
        from diagnose_pipeline69 import diagnose_run
        diagnose_run(out)
    verify_snapshot(ROOT)


def submit(args):
    from prepare_pipeline69 import seal_pipeline
    code=ROOT;cfg=read_config(args.config)
    name='hraf69_'+time.strftime('%Y%m%d_%H%M%S')
    snapshot=seal_pipeline(code,args.config,name)
    logs=code/'slurm_logs';logs.mkdir(exist_ok=True)
    command=['sbatch','--parsable',f'--chdir={code}',f'--output={logs}/pipeline69_%j.out',f'--error={logs}/pipeline69_%j.err']
    if args.refresh_cache:command+=['--gres=gpu:a100_7g.80gb:1','--time=03:00:00']
    command+=[str(snapshot/'pipeline69.slurm'),name]
    if args.refit:command+=['--refit']
    if args.refresh_cache:command+=['--refresh-cache']
    job=int(subprocess.check_output(command,text=True).strip().split(';')[0])
    save_json(code/'run_metadata/pipeline69_latest.json',dict(job=job,snapshot=name,refit=args.refit,refresh_cache=args.refresh_cache,
        output=str(code/'runs'/f'pipeline69_{job}'),reference_AP50=cfg.get('expected_reference',{}).get('AP50'),
        min_delta_pp=cfg['search']['min_delta_pp'],stop_on_first_gain=cfg['search']['stop_on_first_gain'],
        diagnostics_enabled=cfg.get('diagnostics',{}).get('enabled',False)))
    print('Submitted pipeline69 job',job)
    print('tail -f',logs/f'pipeline69_{job}.out')


def adopt(args):
    cfg_path=args.config.resolve()
    if 'experiments' in cfg_path.parts:raise RuntimeError('Never replace a submitted runtime config')
    current=read_config(cfg_path);saved=json.loads(args.bundle.read_text())
    if saved['status']!='complete':raise RuntimeError('Incomplete bundle')
    if saved['config']['detector']!=current['detector']:raise RuntimeError('Detector config changed since this search')
    load_models(saved['config'])
    metric=saved['validation_metrics']
    if current.get('expected_reference') and metric['AP50']<current['expected_reference']['AP50']-1e-8:
        raise RuntimeError('Refusing to replace a stronger incumbent')
    model_dir=ROOT/'artifacts/pipeline69';model_dir.mkdir(parents=True,exist_ok=True)
    models={}
    for kind,spec in saved['config']['models'].items():
        target=model_dir/(kind+'_'+spec['sha256']+'.pt')
        if not target.exists():shutil.copyfile(spec['path'],target)
        if digest(target)!=spec['sha256']:raise RuntimeError('Stable model artifact changed')
        models[kind]={**spec,'path':str(target)}
    backup=cfg_path.with_name(cfg_path.stem+'.before_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
    if backup.exists():raise FileExistsError(backup)
    shutil.copyfile(cfg_path,backup)
    for key in ['cache','feature_recipe','calibration']:current[key]=saved['config'][key]
    current.update(models=models,reference_policy=checked_policy(saved['policy']),
        expected_reference={k:metric[k] for k in ['AP50','AP75','AP50_95']},adopted_bundle=str(args.bundle.resolve()))
    current.pop('previous_reference',None);current.pop('previous_models',None)
    save_json(cfg_path,current)
    print('Adopted incumbent AP50:',100*metric['AP50']);print('Config:',cfg_path);print('Previous config:',backup)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for name in ['submit','run']:
        q=sub.add_parser(name);q.add_argument('--config',type=Path,default=ROOT/'pipeline69_config.json')
        q.add_argument('--refit',action='store_true');q.add_argument('--refresh-cache',action='store_true')
        if name=='run':q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('evaluate');q.add_argument('--output',type=Path,required=True);q.add_argument('--round',type=int,required=True)
    q=sub.add_parser('adopt');q.add_argument('--bundle',type=Path,required=True);q.add_argument('--config',type=Path,default=ROOT/'pipeline69_config.json')
    a=p.parse_args()
    if a.action=='submit':submit(a)
    elif a.action=='run':run(a)
    elif a.action=='adopt':adopt(a)
    else:
        torch.set_num_threads(1);verify_snapshot(ROOT);evaluate_locked(a.output,a.round);verify_snapshot(ROOT)


if __name__=='__main__':main()

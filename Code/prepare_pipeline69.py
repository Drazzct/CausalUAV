"""Seal one complete calibration/fusion workflow, including its exact config."""
from pathlib import Path
import shutil
import subprocess
from region_common import digest,save_json


def seal_pipeline(code,config,name):
    code=Path(code);config=Path(config);target=code/'experiments'/name
    if Path(name).name!=name:raise ValueError('Invalid run name')
    target.mkdir(parents=True,exist_ok=False)
    files=[p for p in (code/'ultralytics').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    names=['pipeline69.py','pipeline69_policy.py','pipeline69_fit.py','pipeline69.slurm','test_pipeline69.py',
        'diagnose_pipeline69.py','test_pipeline69_diagnostics.py',
        'class_reassignment.py','test_class_reassignment.py',
        'region_common.py','region_refiner.py','uncertainty_sweep.py','uncertainty_consensus.py','uncertainty_variants.py',
        'uncertainty_features.py','uncertainty_calibrator.py','class_logit_calibration.py','pre_nms_logits.py',
        'export_class_logits.py','validate_sliced_hraf.py','source.json','hrcd1_environment.sh','confounder.txt',
        'test_pre_nms_logits.py','test_uncertainty_features.py','test_uncertainty_sweep.py',
        'test_uncertainty_variants.py','test_uncertainty_consensus.py','test_train_rerank_selection.py',
        'select_rerank_on_train.py','evaluate_train_locked_rerank.py']
    files.extend(code/n for n in names);inventory={}
    for path in sorted(files):
        rel=path.relative_to(code);dst=target/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dst);inventory[str(rel)]=digest(dst)
        if digest(path)!=inventory[str(rel)]:raise RuntimeError('Source changed while sealing')
    shutil.copyfile(config,target/'pipeline69_config.json');inventory['pipeline69_config.json']=digest(target/'pipeline69_config.json')
    if digest(config)!=inventory['pipeline69_config.json']:raise RuntimeError('Config changed while sealing')
    save_json(target/'manifest.json',dict(name=name,files=inventory,includes_uncommitted_source=True,
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,text=True).strip()))
    inventory['manifest.json']=digest(target/'manifest.json')
    (target/'adapter.sha256').write_text(''.join(f'{sha}  {name}\n' for name,sha in sorted(inventory.items())))
    for rel in [*inventory,'adapter.sha256']:(target/rel).chmod(0o444)
    return target

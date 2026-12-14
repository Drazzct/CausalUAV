"""Prepare a CPU MATLAB run comparing two frozen detector pipelines."""
import datetime
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from prepare_fps_benchmark import ROOT,REPO,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-export',type=Path);args=parser.parse_args()
    source=REPO/'reference_frame/VisDrone2018-DET-toolkit'
    commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    meta=json.loads((ROOT/'run_metadata/sampler_fresh_latest.json').read_text())
    name='official_visdrone_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    snapshot=ROOT/'experiments'/name;out=ROOT/'runs'/name
    shutil.copytree(meta['snapshot'],snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(source,snapshot/'official_toolkit',ignore=shutil.ignore_patterns('.git'))
    for filename in ['eval_official_visdrone.py','run_official_visdrone.m']:shutil.copy2(ROOT/filename,snapshot/filename)
    raw=(source/'utils/calcAccuracy.m').read_text()
    first,body=raw.split('\n',1)
    instrumented=first.replace('AR_500]','AR_500, AP_matrix, AR_matrix, class_samples]').replace('= calcAccuracy(', '= calcAccuracy_inspect(')
    if instrumented==first or 'class_samples' not in instrumented:raise RuntimeError('Unexpected official signature')
    (snapshot/'calcAccuracy_inspect.m').write_text(instrumented+'\n'+body+'\nAP_matrix=AP; AR_matrix=AR; class_samples=evalClass;\n')
    dataset=Path('/home/buiminhquan/datasets/VisDrone/VisDrone2019-DET-val')
    annotation=list((dataset/'annotations').glob('*.txt'))
    if len(annotation)!=548:raise RuntimeError('Incomplete native annotations')
    baseline=REPO/'.worktrees/hrcd-hraf-train-uncertainty/Code/runs/pipeline69_109238/best_bundle.json'
    sampler=Path(meta['output'])/'pipeline/best_bundle.json'
    cases=[]
    for label,path in [('baseline_69441',baseline),('sampler_69954',sampler)]:
        bundle=json.loads(path.read_text())
        if bundle['status']!='complete':raise RuntimeError('Incomplete source bundle')
        cases.append(dict(name=label,bundle=str(path),bundle_sha256=sha(path),expected_local=bundle['validation_metrics'],
            predictions=str((args.reuse_export or out)/label)))
    config=dict(output=str(out),dataset=str(dataset),toolkit=str(snapshot/'official_toolkit'),toolkit_commit=commit,
        annotations_sha256={str(p):sha(p) for p in annotation},cases=cases)
    (snapshot/'official_config.json').write_text(json.dumps(config,indent=2)+'\n')
    if args.reuse_export:
        report=json.loads((args.reuse_export/'export_report.json').read_text())
        if not report['complete']:raise RuntimeError('Previous export incomplete')
        for case in cases:
            row=report['cases'][case['name']]
            for key in ['AP50','AP75','AP50_95']:
                if abs(row['local'][key]-case['expected_local'][key])>1e-8:raise RuntimeError('Wrong reused detector')
            for file_name,expected in row['prediction_files_sha256'].items():
                if sha(Path(case['predictions'])/file_name)!=expected:raise RuntimeError('Reused predictions changed')
        out.mkdir();shutil.copy2(args.reuse_export/'export_report.json',out/'export_report.json')
    (snapshot/'official_runtime.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(snapshot)}\n'
        for p in sorted(snapshot.rglob('*')) if p.is_file()))
    script=snapshot/'official_eval.slurm'
    export_command='true # Reuse parity-checked immutable exports' if args.reuse_export else 'python -u -B eval_official_visdrone.py export --config official_config.json'
    x11=ROOT/'runtime_deps/matlab_x11/usr/lib/x86_64-linux-gnu'
    script.write_text(f'''#!/bin/bash -l
#SBATCH --job-name=VisDrone_Official
#SBATCH --partition=convergence
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
module purge
module load gcc/10 cuda/12.1 matlab/R2024a
source /home/buiminhquan/miniconda3/etc/profile.d/conda.sh
conda activate causaluav
cd '{snapshot}'
export PYTHONPATH='{snapshot}'
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR=/tmp/visdrone_official_${{SLURM_JOB_ID}} MPLCONFIGDIR=/tmp/visdrone_official_mpl_${{SLURM_JOB_ID}}
export VISDRONE_EVAL_CONFIG='{snapshot}/official_config.json'
mkdir -p '{out}'
sha256sum --check --quiet official_runtime.sha256
{export_command}
env LD_LIBRARY_PATH='{x11}':"${{LD_LIBRARY_PATH:-}}" matlab -nodisplay -nosplash -batch "run('run_official_visdrone.m')"
python -u -B eval_official_visdrone.py summarize --config official_config.json
sha256sum --check --quiet official_runtime.sha256
''')
    record=dict(name=name,snapshot=str(snapshot),output=str(out),script=str(script),toolkit_commit=commit,
        stdout=str(ROOT/'slurm_logs'/(name+'.out')),stderr=str(ROOT/'slurm_logs'/(name+'.err')),
        job=None,gpus=0)
    latest=ROOT/'run_metadata/official_eval_latest.json'
    if latest.exists():
        prior=json.loads(latest.read_text());shutil.copy2(latest,ROOT/'run_metadata'/(prior['name']+'.json'))
    if args.reuse_export:record['reused_predictions_from']=str(args.reuse_export)
    latest.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()

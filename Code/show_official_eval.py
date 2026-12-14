"""Display official MATLAB VisDrone comparison without loading a detector."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
m=json.loads((root/'run_metadata/official_eval_latest.json').read_text())
out=Path(m['output']);print('Job:',m.get('job'),'| Log:',m['stdout'])
p=out/'comparison.json'
if p.exists():
    r=json.loads(p.read_text());print('Complete:',r['complete'],'| Toolkit commit:',r['toolkit_commit'])
    print('Pipeline / evaluation                  | AP50    | AP75    | AP50-95')
    for name,c in r['cases'].items():
        for key,label in [('local_percent','local'),('official_percent','official stock'),('official_unique_class_macro_percent','official macro10')]:
            values=c[key]
            print(f'{name+" / "+label:38} | '+ ' | '.join(f'{values[k]:7.3f}%' for k in ['AP50','AP75','AP50_95']))
    print('Sampler minus baseline (percentage points):',r['sampler_minus_baseline_pp'])
    print('Report:',p)
else:
    for filename in ['export_report.json','toolkit_results.json']:
        p=out/filename
        if p.exists():
            r=json.loads(p.read_text());print(filename,'complete:',r['complete'],'cases:',list(r.get('cases',{})))

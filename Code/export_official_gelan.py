"""Run in an isolated official YOLOv9 Python path; export generic COCO backbone only."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

OFFICIAL_SHA = 'c275516cc0451f99871ce9a0f3d244528a9d16ae70c7b1868ec4d3a2754189f2'
TAPS = (19, 22, 25, 28)

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    if hashlib.sha256(a.weights.read_bytes()).hexdigest()!=OFFICIAL_SHA:
        raise RuntimeError('Wrong official generic COCO checkpoint')
    payload=torch.load(a.weights,map_location='cpu',weights_only=False)
    model=(payload.get('ema') or payload['model']).float().eval()
    state={k:v.detach().clone() for k,v in model.state_dict().items() if k.startswith('model.') and int(k.split('.')[1])<29}
    if len(model.yaml['backbone'])!=29:raise RuntimeError('Unexpected official backbone')
    generator=torch.Generator().manual_seed(321);probe=torch.randn(1,3,64,64,generator=generator)
    x=probe;y=[];outputs={}
    with torch.no_grad():
        for m in model.model[:29]:
            if m.f!=-1:x=y[m.f] if isinstance(m.f,int) else [x if j==-1 else y[j] for j in m.f]
            x=m(x);y.append(x)
            if m.i in TAPS:outputs[m.i]=x.clone()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state=state,probe=probe,outputs=outputs,backbone=model.yaml['backbone'],
                    sha256=OFFICIAL_SHA,source='WongKinYiu/yolov9 official COCO yolov9-e.pt'),a.output)
    print('EXPORTED OFFICIAL GELAN-E',len(state),'tensors; four reference outputs',flush=True)

if __name__=='__main__':main()

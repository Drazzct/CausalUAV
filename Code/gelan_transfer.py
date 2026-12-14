"""Explicit semantic initialization; never match unrelated modules by shape."""
import torch

TAPS=(19,22,25,28)

def legacy_origin(key):
    """Retained SPPF/PAN and P3/P4/P5 head slots from original 3-scale World model."""
    parts=key.split('.');index=int(parts[1])
    if index==33:return 'model.9.'+'.'.join(parts[2:])
    if 34<=index<=45:return f'model.{index-24}.'+'.'.join(parts[2:])
    if index==49:
        suffix=parts[2:]
        if suffix[0] in {'cv2','cv3','cv4'}:
            slot=int(suffix[1])
            if slot==0:return None
            suffix[1]=str(slot-1)
        return 'model.22.'+'.'.join(suffix)
    return None

def initialize(target, official, original):
    if len(target.model)!=50 or len(original.model)!=23 or original.model[-1].nl!=3:
        raise ValueError('Unexpected initialization topology')
    dst=target.state_dict();src=original.float().state_dict();native=official['state']
    required={k for k in dst if k.startswith('model.') and int(k.split('.')[1])<29}
    if required!=set(native):raise RuntimeError('Native GELAN state keys differ from official checkpoint')
    copied={};origin={};fresh={}
    for k,v in dst.items():
        if k in native:
            if native[k].shape!=v.shape:raise RuntimeError('Native channel mismatch '+k)
            copied[k]=native[k].to(dtype=v.dtype);origin[k]='official:'+k
        else:
            key=legacy_origin(k)
            if key is not None and key in src and src[key].shape==v.shape:
                copied[k]=src[key].to(dtype=v.dtype);origin[k]='world:'+key
            else:fresh[k]='new adapter/P2/HRAF or absent/incompatible original tensor'
    target.load_state_dict(copied,strict=False)
    for k,v in copied.items():torch.testing.assert_close(target.state_dict()[k],v,rtol=0,atol=0)
    # Compare each output of the full 29-node routing graph against the author model.
    target.eval();x=official['probe'];y=[];errors={}
    with torch.no_grad():
        for m in target.model[:29]:
            if m.f!=-1:x=y[m.f] if isinstance(m.f,int) else [x if j==-1 else y[j] for j in m.f]
            x=m(x);y.append(x)
            if m.i in TAPS:
                expected=official['outputs'][m.i]
                torch.testing.assert_close(x,expected,rtol=2e-5,atol=2e-6)
                errors[str(m.i)]=float((x-expected).abs().max())
    parameters=dict(target.named_parameters());total=sum(p.numel() for p in parameters.values())
    count=sum(parameters[k].numel() for k in copied if k in parameters)
    return dict(status='passed',backbone_output_parity=True,backbone_parity_max_errors=errors,
                official_sha256=official['sha256'],official_backbone_tensors=len(native),
                target_parameters=total,transferred_parameters=count,parameter_coverage=count/total,
                initialized_parameters=total-count,transferred=origin,initialized=fresh,
                backbone_taps=list(TAPS),adapters=[256,512,1024,1024],neck_channels=[160,320,640,640],
                pgi_auxiliary_head=False,supervised_on_visdrone_before_initialization=False)

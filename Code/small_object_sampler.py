"""Class-balanced crop targets selected from TRAIN labels, not validation errors."""
import math
import random
import numpy as np
from crop_policy import select_window


def balanced_window(boxes,classes,width,height,side,class_weights,rng=random):
    boxes=np.asarray(boxes,dtype=np.float64).reshape(-1,4)*[width,height,width,height]
    classes=np.asarray(classes).reshape(-1).astype(int)
    cw,ch=min(side,width),min(side,height);scale=1536/max(width,height)
    eligible=[]
    for i,(cx,cy,bw,bh) in enumerate(boxes):
        if bw<=0 or bh<=0 or min(bw,bh)*scale>=16:continue
        mx,my=max(16.,.25*bw),max(16.,.25*bh)
        lo=np.maximum([cx-bw/2-mx,cy-bh/2-my],[0,0])
        hi=np.minimum([cx+bw/2+mx,cy+bh/2+my],[width,height])
        xmin,xmax=max(0,math.ceil(hi[0]-cw)),min(width-cw,math.floor(lo[0]))
        ymin,ymax=max(0,math.ceil(hi[1]-ch)),min(height-ch,math.floor(lo[1]))
        if xmin<=xmax and ymin<=ymax:eligible.append((i,xmin,xmax,ymin,ymax))
    targeted=bool(eligible) and rng.random()<.75
    if targeted:
        entry=rng.choices(eligible,weights=[class_weights[classes[x[0]]] for x in eligible],k=1)[0]
        i,xmin,xmax,ymin,ymax=entry;x,y=rng.randint(xmin,xmax),rng.randint(ymin,ymax)
        return (x,y,x+cw,y+ch),dict(targeted=True,target_index=i,target_class=int(classes[i]),eligible=len(eligible))
    # The same 25% uniform exposure/fallback as the source policy, without
    # consuming a second object-selection draw in the legacy sampler.
    x,y=rng.randint(0,width-cw),rng.randint(0,height-ch)
    return (x,y,x+cw,y+ch),dict(targeted=False,target_index=None,eligible=len(eligible))

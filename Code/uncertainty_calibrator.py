"""Small supervised calibration model; the HRAF detector is never trained here."""
import torch
from torch import nn
import torch.nn.functional as F


class Calibrator(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(dimensions,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.foreground=nn.Linear(32,1);self.classes=nn.Linear(32,10);self.quality=nn.Linear(32,1)
    def forward(self,x):
        z=self.trunk(x)
        return self.foreground(z).squeeze(1),self.classes(z),self.quality(z).squeeze(1)


def objective(outputs,fg,cls,quality):
    f,c,q=outputs
    foreground=F.binary_cross_entropy_with_logits(f,fg)
    positive=fg>.5
    classification=F.cross_entropy(c[positive],cls[positive]) if positive.any() else c.sum()*0
    localization=F.smooth_l1_loss(q.sigmoid(),quality)
    return foreground+classification+.5*localization,dict(foreground=foreground.detach(),classification=classification.detach(),localization=localization.detach())


@torch.no_grad()
def predict(model,features,mean,scale):
    mean=torch.as_tensor(mean,dtype=torch.float32);scale=torch.as_tensor(scale,dtype=torch.float32)
    model.eval();f=[];c=[];q=[]
    for x in torch.as_tensor(features,dtype=torch.float32).split(8192):
        a,b,d=model((x-mean)/scale);f.append(a.sigmoid());c.append(b.softmax(1));q.append(d.sigmoid())
    if not f:return dict(foreground=torch.empty(0),classes=torch.empty(0,10),quality=torch.empty(0))
    return dict(foreground=torch.cat(f),classes=torch.cat(c),quality=torch.cat(q))

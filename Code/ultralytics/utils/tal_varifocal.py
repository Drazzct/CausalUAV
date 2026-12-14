"""Varifocal weighting applied to the existing TAL soft class targets.

Reference: Zhang et al., CVPR2021, https://arxiv.org/abs/2008.13367.
We retain TAL targets and sum/target-score normalization, not VFNet's complete
IoU-target/assignment/head recipe. Focal weights remain differentiable.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TALVarifocalBCE(nn.Module):
    def __init__(self,alpha=.75,gamma=2.):
        super().__init__()
        self.alpha=alpha
        self.gamma=gamma

    def forward(self,logits,targets):
        with torch.autocast(device_type=logits.device.type,enabled=False):
            logits,targets=logits.float(),targets.float()
            positive=targets>0
            weights=torch.where(positive,targets,self.alpha*logits.sigmoid().pow(self.gamma))
            return F.binary_cross_entropy_with_logits(logits,targets,reduction='none')*weights

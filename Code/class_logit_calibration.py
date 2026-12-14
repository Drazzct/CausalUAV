"""Conditional class calibration with a matched post-NMS feature control."""
import numpy as np
import torch
from torch import nn
from uncertainty_features import NAMES,apply_policy

LOGIT_NAMES=NAMES+[f'raw_class_logit_{i}' for i in range(10)]


def class_features(features, logits, include_logits):
    features=np.asarray(features,dtype=np.float32).reshape(-1,len(NAMES))
    logits=np.asarray(logits,dtype=np.float32).reshape(-1,10)
    if len(features)!=len(logits) or not np.isfinite(logits).all():
        raise ValueError('Invalid proposal-to-logit alignment')
    return np.concatenate([features,logits if include_logits else np.zeros_like(logits)],1)


class ClassCalibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(len(LOGIT_NAMES),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,10))
    def forward(self,x):return self.layers(x)


@torch.no_grad()
def predict_classes(model, features, mean, scale):
    model.eval();output=[]
    for x in torch.as_tensor(features,dtype=torch.float32).split(8192):
        output.append(model((x-mean)/scale).softmax(1))
    return torch.cat(output) if output else torch.empty(0,10)


def apply_class_calibration(pred,base_scores,features,estimates,probabilities,n_full,shape,alpha):
    # Apply the same all-proposal conditional class score correction for both
    # feature ablations. Foreground and localization heads stay frozen.
    x=np.asarray(features,dtype=np.float32).copy();x[:,9]=1.
    e={**estimates,'classes':probabilities}
    return apply_policy(pred,base_scores,x,e,n_full,shape,dict(fg_alpha=.25,cls_alpha=alpha,vote_alpha=.50))

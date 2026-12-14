"""DCR-inspired region classification; detector weights and geometry stay frozen.

This is a new adaptation, not the official DCR architecture or a novelty claim.
The classifier reranks existing class candidates before final cross-view NMS.
It cannot recover objects/classes absent from those candidates.
"""
import hashlib
import sqlite3
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet50
from ultralytics.utils.metrics import box_iou

BACKGROUND = 10


def partition(image):
    group = Path(image).stem.split('_')[0]
    holdout = int(hashlib.sha256(('region-v1:' + group).encode()).hexdigest()[:8], 16) % 10 == 0
    return 'holdout' if holdout else 'fit'


def read_ignore(image):
    path = Path(image).parent.parent / 'annotations' / (Path(image).stem + '.txt')
    rows = []
    for line in path.read_text().splitlines():
        fields = [float(x) for x in line.strip().split(',') if x.strip()]
        if len(fields) < 6: raise ValueError(f'Invalid annotation {path}')
        x, y, w, h, valid, cls = fields[:6]
        if valid == 0 or not 1 <= cls <= 10:
            if w > 0 and h > 0: rows.append([x, y, x + w, y + h])
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def assign_regions(boxes, gt, classes, ignored):
    """Class-independent GT assignment; ambiguous IoU and ignore overlaps excluded.

    Foreground >=.5 IoU; background <.3 IoU. Ignore threshold is intersection over
    candidate area, because a large ignored region can contain a small proposal.
    """
    boxes, gt, ignored = [x.float().reshape(-1, 4) for x in (boxes, gt, ignored)]
    target = torch.full((len(boxes),), -1, dtype=torch.long)
    if not len(boxes): return target
    if len(gt):
        overlap, matched = box_iou(boxes, gt).max(1)
        target[overlap < .3] = BACKGROUND
        positive = overlap >= .5
        target[positive] = classes.long()[matched[positive]]
    else:
        target[:] = BACKGROUND
    if len(ignored):
        inter = (torch.minimum(boxes[:, None, 2:], ignored[None, :, 2:]) -
                 torch.maximum(boxes[:, None, :2], ignored[None, :, :2])).clamp(min=0).prod(2)
        area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(1).clamp(min=1e-6)
        target[(inter / area[:, None]).max(1).values >= .5] = -1
    target[((boxes[:, 2:] - boxes[:, :2]) <= 0).any(1)] = -1
    return target


def region_patch(image, box, size=224, context=1.2):
    """Native pixels, bounded context, aspect-ratio preserving padding, BGR uint8."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = map(float, box)
    if not np.isfinite([x0, y0, x1, y1]).all() or x1 <= x0 or y1 <= y0:
        raise ValueError('Invalid proposal')
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * context, (y1 - y0) * context
    left = int(np.clip(np.floor(cx - bw / 2), 0, w - 1))
    top = int(np.clip(np.floor(cy - bh / 2), 0, h - 1))
    right = int(np.clip(np.ceil(cx + bw / 2), left + 1, w))
    bottom = int(np.clip(np.ceil(cy + bh / 2), top + 1, h))
    crop = image[top:bottom, left:right]
    factor = size / max(crop.shape[:2])
    rw, rh = max(1, round(crop.shape[1] * factor)), max(1, round(crop.shape[0] * factor))
    resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = np.empty((size, size, 3), dtype=np.uint8); out[:] = (103, 116, 123)
    ox, oy = (size - rw) // 2, (size - rh) // 2
    out[oy:oy + rh, ox:ox + rw] = resized
    return out


def build_classifier(pretrained=None):
    model = resnet50(weights=None)
    if pretrained:
        state = torch.load(pretrained, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
    model.fc = nn.Linear(model.fc.in_features, 11)
    nn.init.normal_(model.fc.weight, std=.01); nn.init.zeros_(model.fc.bias)
    return model


def normalize(images):
    # Inputs are RGB uint8 NCHW, matching cached patches and online refinement.
    mean = images.new_tensor([.485, .456, .406], dtype=torch.float32)[None, :, None, None]
    std = images.new_tensor([.229, .224, .225], dtype=torch.float32)[None, :, None, None]
    return (images.float() / 255. - mean) / std


class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, database, subset):
        self.database = str(Path(database).resolve()); self.connection = None
        with sqlite3.connect(f'file:{self.database}?mode=ro', uri=True) as c:
            rows = c.execute('SELECT id, label FROM patches WHERE subset=? ORDER BY id', (subset,)).fetchall()
        self.ids = [r[0] for r in rows]; self.labels = [r[1] for r in rows]

    def __len__(self): return len(self.ids)

    def __getitem__(self, index):
        if self.connection is None:
            cv2.setNumThreads(0)
            self.connection = sqlite3.connect(f'file:{self.database}?mode=ro', uri=True)
        label, blob = self.connection.execute('SELECT label, jpeg FROM patches WHERE id=?', (self.ids[index],)).fetchone()
        bgr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None: raise RuntimeError('Corrupted patch')
        rgb = np.ascontiguousarray(bgr[..., ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb), label


def blend_scores(candidates, probabilities, alpha=.25):
    """Geometric confidence blend for existing classes; alpha=0 is exact control.

    Background competes in the 11-way softmax. No GT is read, no class/box added.
    The same fixed conf=.20 is applied after reranking by the caller.
    """
    if not 0 <= alpha <= 1: raise ValueError('Invalid alpha')
    if probabilities.shape != (len(candidates), 11): raise ValueError('Invalid probability shape')
    out = candidates.clone()
    if alpha and len(out):
        p = probabilities[torch.arange(len(out), device=out.device), out[:, 5].long()]
        out[:, 4] = out[:, 4].clamp(min=1e-9).pow(1 - alpha) * p.clamp(min=1e-9).pow(alpha)
    return out

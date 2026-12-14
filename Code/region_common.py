"""Frozen detector provenance and unchanged local Ultralytics AP protocol."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = Path(os.environ.get('HRAF_REGION_CODE_DIR', ROOT))
NAMES = dict(enumerate(['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
                        'tricycle', 'awning-tricycle', 'bus', 'motor']))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source():
    return json.loads((ROOT / 'source.json').read_text())


def verify():
    for line in (ROOT / 'adapter.sha256').read_text().splitlines():
        sha, rel = line.split(maxsplit=1)
        p = ROOT / rel
        if not p.resolve().is_relative_to(ROOT) or digest(p) != sha:
            raise RuntimeError(f'Runtime changed: {rel}')
    spec = source()
    for path, sha in [(spec['checkpoint'], spec['sha256']),
                      (spec['classifier_pretrained']['path'], spec['classifier_pretrained']['sha256'])]:
        if digest(path) != sha:
            raise RuntimeError(f'Artifact changed: {path}')
    return digest(ROOT / 'adapter.sha256')


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def local_ap(records, key='merged', expected=(548, 38759)):
    import numpy as np
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics
    if expected and (len(records), sum(len(r['gt_classes']) for r in records)) != expected:
        raise RuntimeError('Incomplete evaluation cache')
    validator = DetectionValidator(args=dict(plots=False, conf=.20, iou=.50))
    tp, scores, pc, tc = [], [], [], []
    for r in records:
        p = torch.tensor(r[key], dtype=torch.float32).reshape(-1, 6)
        g = torch.tensor(r['gt_boxes'], dtype=torch.float32).reshape(-1, 4)
        c = torch.tensor(r['gt_classes'], dtype=torch.float32)
        tp.append(validator._process_batch(p, g, c).numpy())
        scores.append(p[:, 4].numpy()); pc.append(p[:, 5].numpy()); tc.append(c.numpy())
    m = DetMetrics(names=NAMES)
    m.process(tp=np.concatenate(tp), conf=np.concatenate(scores), pred_cls=np.concatenate(pc),
              target_cls=np.concatenate(tc))
    return dict(AP50=float(m.box.map50), AP75=float(m.box.map75), AP50_95=float(m.box.map),
                per_class_AP50={NAMES[int(c)]: float(ap) for c, ap in zip(m.ap_class_index, m.box.ap50)})

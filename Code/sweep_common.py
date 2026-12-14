"""Fixed HRAF protocol and the five controlled training recipes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INITIAL = Path('/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf/Code/yolov8x-hrcd1-init.pt')
INITIAL_SHA = '53a00dd352d8bf1242d46e62b290655704963070a62a5cbc39e2c07cc0c478cf'
PROFILES = {
    'A': dict(lr0=.001, warmup_bias_lr=.1, mixup=.4),
    'B': dict(lr0=.001, warmup_bias_lr=0., mixup=.4),
    'C': dict(lr0=.001, warmup_bias_lr=0., mixup=0.),
    'D': dict(lr0=.0005, warmup_bias_lr=0., mixup=.4),
    'E': dict(lr0=.002, warmup_bias_lr=0., mixup=.4),
}


def recipe(profile, output, preflight=False):
    selected = PROFILES[profile]
    return dict(model=str(ROOT/'ultralytics/cfg/models/v8/yolov8x-worldv2-gelan-e-hraf-p2.yaml'),
                pretrained=str(Path(output).resolve()/'initialization/combined.pt'), data=str(ROOT/'ultralytics/data/VisDrone.yaml'),
                project=str(Path(output).resolve()), name='preflight' if preflight else 'detector',
                exist_ok=False, epochs=75, batch=4 if preflight else 8,
                imgsz=1536, device='0' if preflight else '0,1', workers=0 if preflight else 8,
                seed=0, deterministic=True, optimizer='AdamW', lrf=.01, cos_lr=False,
                momentum=.937, warmup_epochs=3., warmup_momentum=.8, weight_decay=.0005,
                nbs=64, mosaic=1., copy_paste=0., close_mosaic=0,
                scale=.5, translate=.1, fliplr=.5, hsv_h=.015, hsv_s=.7, hsv_v=.4,
                amp=True, cache=False, conf=.20, iou=.50, max_det=300,
                box=7.5, cls=.5, dfl=1.5, save=True, save_period=-1,
                patience=100, plots=False, val=True, **selected)


def metrics_row(metrics):
    return dict(AP50=float(metrics['metrics/mAP50(B)']), AP75=float(metrics['metrics/mAP75(B)']),
                AP50_95=float(metrics['metrics/mAP50-95(B)']))


def load_suite(path):
    value=json.loads(Path(path).read_text())
    if value['profiles'] != PROFILES or value['initial_sha256'] != INITIAL_SHA:
        raise RuntimeError('Suite recipe/pretrained contract changed')
    return value

"""Evaluate frozen HRAF with full-frame + overlapping native-image crops.

Uses the original training snapshot's validator, labels, class mapping and AP.
Crop coordinates depend only on image dimensions, never validation annotations.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ORIGINAL = Path('/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf/Code')
RUN = 'hrcd_hraf_x1536_b8_20261010'
EXPECTED_SHA = '5776b9d1701f2fdb74719d1f4ce415078fede9a9b15e9d1ee5ff508f2cc1c9fc'


def starts(length, size, overlap):
    if length <= 0 or size <= 0 or not 0 <= overlap < 1:
        raise ValueError('Invalid slicing geometry')
    if length <= size:
        return [0]
    step = max(1, round(size * (1 - overlap)))
    return sorted(set([*range(0, length-size+1, step), length-size]))


def tiles(height, width, size, overlap=.2):
    return [(x, y, min(x+size, width), min(y+size, height))
            for y in starts(height, size, overlap)
            for x in starts(width, size, overlap)]


def restore_crop(pred, input_shape, crop_shape, origin):
    from ultralytics.utils import ops
    pred = pred.clone()
    ops.scale_boxes(input_shape, pred[:, :4], crop_shape)
    pred[:, [0, 2]] += origin[0]
    pred[:, [1, 3]] += origin[1]
    return pred


def merge_predictions(pred, iou=.5, max_det=300):
    from torchvision.ops import batched_nms
    if len(pred) == 0:
        return pred
    keep = batched_nms(pred[:, :4], pred[:, 4], pred[:, 5].long(), iou)
    return pred[keep[:max_det]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tiles', type=int, nargs='+', default=[0, 1024, 768])
    parser.add_argument('--tile-imgsz', type=int, default=1536)
    parser.add_argument('--tile-batch', type=int, default=4)
    parser.add_argument('--overlap', type=float, default=.2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-sha256')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run on a Slurm GPU allocation')
    if args.tile_imgsz % 32 or args.tile_imgsz <= 0 or args.tile_batch <= 0:
        raise ValueError('Invalid image size or batch')
    if any(t < 0 for t in args.tiles) or not 0 <= args.overlap < 1:
        raise ValueError('Invalid tile settings')
    snapshot = ORIGINAL / 'experiments' / RUN
    runtime = Path(__file__).resolve().parent
    sys.path.insert(0, str(runtime))
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLOWorld
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    from ultralytics.utils.torch_utils import init_seeds
    from prepare_hrcd1_experiment import digest, verify
    from run_hrcd1_experiment import assert_four_scale

    assert Path(ultralytics.__file__).resolve().is_relative_to(runtime)
    checksum = (snapshot.parent / (RUN + '.manifest.sha256')).read_text().strip()
    manifest = verify(snapshot, checksum)
    if bool(args.checkpoint) != bool(args.checkpoint_sha256):
        raise ValueError('Custom checkpoint requires its explicit SHA256')
    checkpoint = args.checkpoint or ORIGINAL / 'runs/detect' / RUN / 'weights/best.pt'
    expected_sha = args.checkpoint_sha256 or EXPECTED_SHA
    if digest(checkpoint) != expected_sha:
        raise RuntimeError('Reference checkpoint changed')
    root = args.output or Path(__file__).resolve().parent / 'runs/sliced_hraf' / os.environ['SLURM_JOB_ID']
    root.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=expected_sha,
                  source_snapshot=str(snapshot), source_manifest_sha256=checksum,
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  job_id=os.environ['SLURM_JOB_ID'], complete=False,
                  protocol=dict(conf=.20, iou=.50, imgsz=1536, batch=8, half=False,
                                max_det=300, split='val', tile_imgsz=args.tile_imgsz,
                                tile_batch=args.tile_batch, overlap=args.overlap,
                                internal_edge_filter_pixels=2, merge='class-aware NMS'),
                  evaluations=[])

    def save():
        tmp = root / 'summary.tmp.json'
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        tmp.replace(root / 'summary.json')

    save()
    for tile_size in args.tiles:
        init_seeds(0, deterministic=True)
        model = YOLOWorld(str(checkpoint))
        assert_four_scale(model.model)
        base = model._smart_load('validator')
        counters = dict(crop_count=0, cap_reached_images=0, cropped_seconds=0.)

        from sliced_hraf_validator import make_sliced_validator
        SlicedValidator = make_sliced_validator(base, tile_size, args, counters)

        label = 'full' if not tile_size else f'tile{tile_size}'
        print(f'EVALUATING {label}', flush=True)
        start = time.perf_counter()
        metrics = model.val(data=str(snapshot / manifest['recipe']['data']), device=0,
                            imgsz=1536, batch=8, conf=.20, iou=.50, half=False, max_det=300,
                            augment=False, plots=False, workers=8, verbose=False,
                            validator=SlicedValidator, project=str(root), name=label, exist_ok=False)
        seconds = time.perf_counter()-start
        row = dict(variant=label, tile_size=tile_size, mAP50=float(metrics.box.map50),
                   mAP75=float(metrics.box.map75), mAP50_95=float(metrics.box.map),
                   precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                   wall_seconds=seconds, wall_ms_per_image=1000*seconds/548,
                   **counters,
                   per_class_AP50={metrics.names[int(k)]:float(v) for k,v in
                                   zip(metrics.box.ap_class_index, metrics.box.ap50)},
                   per_class_AP50_95={metrics.names[int(k)]:float(v) for k,v in
                                      zip(metrics.box.ap_class_index, metrics.box.ap)})
        # Crop work happens in update_metrics: use wall time, not the default
        # Ultralytics inference-time field, which does not include those crops.
        report['evaluations'].append(row)
        save()
        print('RESULT', json.dumps(row), flush=True)
        if expected_sha == EXPECTED_SHA and not tile_size and abs(row['mAP50']-.6777785101053002) > 1e-4:
            raise RuntimeError('Baseline reproduction failed; abort crop comparison')
        del model, metrics
        gc.collect()
        torch.cuda.empty_cache()
    if digest(checkpoint) != expected_sha:
        raise RuntimeError('Checkpoint modified during evaluation')
    verify(snapshot, checksum)
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()

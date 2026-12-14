"""Read-only detection error analysis; GT never changes inference or model fitting."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import box_iou

from region_common import NAMES, save_json

GT_ERRORS = ('correct', 'matching_competition', 'wrong_class_nearby', 'localization', 'no_nearby_box')
PRED_ERRORS = ('true_positive', 'duplicate', 'classification', 'localization', 'class_and_localization', 'background')
CACHE_ERRORS = ('no_good_cached_box', 'good_same_class_candidate_unrecovered', 'only_wrong_class_good_candidates')


def official_pairs(overlap, same_class, threshold=.5):
    """Return GT/detection indices using this repo's AP matching convention."""
    values = (overlap * same_class).cpu().numpy()
    pairs = np.array(np.nonzero(values >= threshold)).T
    if len(pairs) > 1:
        pairs = pairs[values[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    return pairs.reshape(-1, 2)


def _best(overlap):
    return overlap.max(1).values if overlap.shape[1] else torch.zeros(overlap.shape[0])


def _ignore_flags(pred, ignored, threshold):
    if not len(pred) or not len(ignored):
        return torch.zeros(len(pred), dtype=torch.bool)
    inter = (torch.minimum(pred[:, None, 2:4], ignored[None, :, 2:]) -
             torch.maximum(pred[:, None, :2], ignored[None, :, :2])).clamp(min=0).prod(2)
    area = (pred[:, 2:4] - pred[:, :2]).clamp(min=0).prod(1).clamp(min=1e-6)
    return (inter / area[:, None]).max(1).values >= threshold


def analyze_image(pred, candidates, gt_boxes, gt_classes, ignored=(), match_iou=.5, near_iou=.1, fp_ignore_ioa=.5):
    """Exclusive GT and prediction categories, plus independent cache coverage.

    Wrong-class overlap is evidence of a nearby differently labelled prediction,
    not proof that a particular neighboring object's true class was confused.
    Coverage counts are not AP or one-to-one recall upper bounds.
    """
    if not 0 < near_iou < match_iou <= 1:
        raise ValueError('Invalid diagnostic IoU thresholds')
    p = torch.as_tensor(pred, dtype=torch.float32).reshape(-1, 6)
    raw = torch.as_tensor(candidates, dtype=torch.float32).reshape(-1, 6)
    g = torch.as_tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4)
    cls = torch.as_tensor(gt_classes, dtype=torch.long)
    ignored = torch.as_tensor(ignored, dtype=torch.float32).reshape(-1, 4)
    if len(g) != len(cls):
        raise ValueError('GT alignment changed')
    overlap = box_iou(g, p[:, :4])
    same = cls[:, None] == p[None, :, 5].long()
    pairs = official_pairs(overlap, same, match_iou)
    used_gt = set(pairs[:, 0].tolist()); used_pred = set(pairs[:, 1].tolist())
    best_any = _best(overlap); best_same = _best(overlap * same)
    raw_overlap = box_iou(g, raw[:, :4])
    raw_same = cls[:, None] == raw[None, :, 5].long()
    raw_any = _best(raw_overlap); raw_own = _best(raw_overlap * raw_same)
    gt_rows = []
    for i in range(len(g)):
        if i in used_gt:
            category = 'correct'
        elif best_same[i] >= match_iou:
            category = 'matching_competition'
        elif best_any[i] >= match_iou:
            category = 'wrong_class_nearby'
        elif best_any[i] >= near_iou:
            category = 'localization'
        else:
            category = 'no_nearby_box'
        cache_error = None
        if category != 'correct':
            cache_error = ('no_good_cached_box' if raw_any[i] < match_iou else
                           'good_same_class_candidate_unrecovered' if raw_own[i] >= match_iou else
                           'only_wrong_class_good_candidates')
        size = float((g[i, 2:] - g[i, :2]).clamp(min=0).prod().sqrt())
        size_bin = 'small' if size < 32 else 'medium' if size < 96 else 'large'
        gt_rows.append(dict(index=i, class_id=int(cls[i]), error=category, cache_error=cache_error,
                            size_bin=size_bin, best_final_iou=float(best_any[i]),
                            best_final_same_class_iou=float(best_same[i]),
                            best_cached_iou=float(raw_any[i]), best_cached_same_class_iou=float(raw_own[i])))
    ignore_flags = _ignore_flags(p, ignored, fp_ignore_ioa)
    pred_rows = []
    for i in range(len(p)):
        any_iou = float(overlap[:, i].max()) if len(g) else 0.
        own_iou = float((overlap[:, i] * same[:, i]).max()) if len(g) else 0.
        gt_index = int(overlap[:, i].argmax()) if len(g) and any_iou >= near_iou else None
        if i in used_pred:
            category = 'true_positive'
        elif own_iou >= match_iou:
            category = 'duplicate'
        elif any_iou >= match_iou:
            category = 'classification'
        elif own_iou >= near_iou:
            category = 'localization'
        elif any_iou >= near_iou:
            category = 'class_and_localization'
        else:
            category = 'background'
        pred_rows.append(dict(index=i, class_id=int(p[i, 5]), error=category,
                              nearest_gt_class=int(cls[gt_index]) if gt_index is not None else None,
                              ignored_overlap_fp=bool(ignore_flags[i]) and category != 'true_positive'))
    assert len(gt_rows) == len(g) and len(pred_rows) == len(p)
    return dict(gt=gt_rows, predictions=pred_rows)


def _class_bucket():
    return dict(gt=0, gt_errors=Counter(), prediction_errors=Counter(), cache_errors=Counter(),
                cached_covered_any=0, cached_covered_same_class=0, ignored_overlap_fp=0,
                size_gt=Counter(), size_correct=Counter())


def diagnose_run(out):
    """Run after a completed search, on frozen baseline and selected predictions."""
    from pipeline69 import Pipeline69, read_cache, read_config
    from pipeline69_policy import apply_pipeline
    from region_common import local_ap
    from region_refiner import read_ignore
    from uncertainty_features import partition

    out = Path(out)
    summary = json.loads((out / 'summary.json').read_text())
    if not summary['complete']:
        raise RuntimeError('Search must finish before diagnosis')
    best = json.loads((out / 'best_bundle.json').read_text())
    cfg = best['config']; reference_cfg = read_config(out / 'requested_config.json')
    spec = cfg['diagnostics']
    selected = Pipeline69.from_bundle(out / 'best_bundle.json')
    reference = Pipeline69(reference_cfg)
    same_models = (cfg['feature_recipe'] == reference_cfg['feature_recipe'] and
                   {k: v['sha256'] for k, v in cfg['models'].items()} ==
                   {k: v['sha256'] for k, v in reference_cfg['models'].items()})
    dest = out / 'diagnostics'; dest.mkdir(exist_ok=False)
    protocol = dict(match_iou=spec['match_iou'], near_iou=spec['near_iou'], fp_ignore_ioa=spec['fp_ignore_ioa'],
                    conf=.20, selected_policy=best['policy'], reference_policy=reference_cfg['reference_policy'],
                    gt_matching='exact local Ultralytics AP one-to-one convention, same class first',
                    prediction_categories='exclusive; duplicate before classification before localization',
                    gt_categories='exclusive; unmatched same-class overlap recorded as matching competition',
                    coverage='independent per-GT cached IoU coverage, not AP or one-to-one oracle recall',
                    ignored_predictions='retained for identical AP protocol; FP ignore overlaps flagged separately',
                    native_size_bins='sqrt native GT area: small <32, medium [32,96), large >=96 pixels',
                    hard_examples_split='train_tune only', model_fitting_during_diagnosis=False,
                    validation_used_for_development=True, independent_test=False,
                    source_sha256=cfg['detector']['sha256'])
    save_json(dest / 'protocol.json', protocol)
    reports = {}
    for split in spec['splits']:
        save_json(dest / 'progress.json', dict(complete=False, split=split, images_done=0))
        records = read_cache(cfg, 'train' if split == 'train_tune' else 'val')
        if split == 'train_tune':
            records = [r for r in records if partition(r['image']) == 'tune']
        buckets = {i: _class_bucket() for i in NAMES}
        confusions = Counter(); reference_records = []; selected_records = []
        hard_path = dest / ('train_hard_examples.jsonl' if split == 'train_tune' else 'val_errors_readonly.jsonl')
        with hard_path.open('w') as errors:
            for number, record in enumerate(records, 1):
                args = (record['candidates'], record['candidate_logits'], len(record['full']), record['shape'])
                prepared = selected.prepare(*args)
                pred = apply_pipeline(**prepared, policy=selected.policy)
                base = (apply_pipeline(**prepared, policy=reference.policy) if same_models else
                        reference.predict_candidates(*args))
                shared = dict(gt_boxes=record['gt_boxes'], gt_classes=record['gt_classes'])
                selected_records.append(dict(**shared, merged=pred.tolist()))
                reference_records.append(dict(**shared, merged=base.tolist()))
                detail = analyze_image(pred, record['candidates'], record['gt_boxes'], record['gt_classes'],
                                       read_ignore(record['image']), spec['match_iou'], spec['near_iou'], spec['fp_ignore_ioa'])
                for row in detail['gt']:
                    b = buckets[row['class_id']]; b['gt'] += 1
                    b['gt_errors'][row['error']] += 1; b['size_gt'][row['size_bin']] += 1
                    b['size_correct'][row['size_bin']] += int(row['error'] == 'correct')
                    b['cached_covered_any'] += int(row['best_cached_iou'] >= spec['match_iou'])
                    b['cached_covered_same_class'] += int(row['best_cached_same_class_iou'] >= spec['match_iou'])
                    if row['cache_error']:
                        b['cache_errors'][row['cache_error']] += 1
                        errors.write(json.dumps(dict(image=record['image'], gt_box=record['gt_boxes'][row['index']],
                                                     **row)) + '\n')
                for row in detail['predictions']:
                    b = buckets[row['class_id']]; b['prediction_errors'][row['error']] += 1
                    b['ignored_overlap_fp'] += int(row['ignored_overlap_fp'])
                    if row['error'] == 'classification':
                        confusions[(row['nearest_gt_class'], row['class_id'])] += 1
                if number % 250 == 0:
                    save_json(dest / 'progress.json', dict(complete=False, split=split, images_done=number, images=len(records)))
                    print('PIPELINE DIAGNOSTICS', split, number, '/', len(records), flush=True)
        expected = (len(records), sum(len(r['gt_classes']) for r in records))
        selected_ap = local_ap(selected_records, expected=expected)
        reference_ap = local_ap(reference_records, expected=expected)
        if split == 'val':
            for key in ['AP50', 'AP75', 'AP50_95']:
                if abs(selected_ap[key] - best['validation_metrics'][key]) > 1e-6:
                    raise RuntimeError('Diagnostic predictions differ from selected validation result')
                if reference_cfg.get('expected_reference') and abs(reference_ap[key] - reference_cfg['expected_reference'][key]) > 1e-6:
                    raise RuntimeError('Diagnostic reference differs from requested baseline')
        for i, b in buckets.items():
            b['class_name'] = NAMES[i]
            for key in GT_ERRORS: b['gt_errors'].setdefault(key, 0)
            for key in CACHE_ERRORS: b['cache_errors'].setdefault(key, 0)
            for key in PRED_ERRORS: b['prediction_errors'].setdefault(key, 0)
            b['AP50'] = selected_ap['per_class_AP50'].get(NAMES[i])
            b['recall50_fixed_conf'] = b['gt_errors']['correct'] / b['gt'] if b['gt'] else None
            assert sum(b['gt_errors'].values()) == b['gt']
            assert sum(b['cache_errors'].values()) == b['gt'] - b['gt_errors']['correct']
        report = dict(complete=True, split=split, images=expected[0], objects=expected[1],
                      reference_metrics=reference_ap, selected_metrics=selected_ap, per_class=buckets,
                      classification_overlap_pairs=[dict(gt=NAMES[a], predicted=NAMES[b], count=count)
                                                    for (a, b), count in confusions.most_common(20)])
        save_json(dest / (split + '.json'), report)
        with (dest / (split + '_classes.csv')).open('w') as stream:
            fields = ['class', 'GT', 'AP50', 'recall50_fixed_conf', *GT_ERRORS,
                      'cached_covered_any', 'cached_covered_same_class', *CACHE_ERRORS, 'ignored_overlap_fp']
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for b in buckets.values():
                writer.writerow({'class': b['class_name'], 'GT': b['gt'], 'AP50': b['AP50'],
                                 'recall50_fixed_conf': b['recall50_fixed_conf'], **b['gt_errors'],
                                 'cached_covered_any': b['cached_covered_any'],
                                 'cached_covered_same_class': b['cached_covered_same_class'],
                                 **b['cache_errors'], 'ignored_overlap_fp': b['ignored_overlap_fp']})
        reports[split] = dict(path=str(dest / (split + '.json')), metrics=selected_ap)
        print('PIPELINE DIAGNOSED', split, json.dumps(selected_ap), flush=True)
    save_json(dest / 'summary.json', dict(complete=True, reports=reports, hard_examples_train_only=True))
    save_json(dest / 'progress.json', dict(complete=True, reports=list(reports)))

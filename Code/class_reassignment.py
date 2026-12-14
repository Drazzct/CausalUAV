"""Gated reassignment of frozen fused boxes; scoring never reads GT."""
from collections import Counter

import torch
from torchvision.ops import batched_nms, box_iou


GATE_KEYS = {'prob_min', 'margin_min', 'fg_min', 'raw_min', 'logit_gap_max',
             'require_cross_view', 'cross_iou', 'cross_prob_min'}


def checked_gate(gate):
    if gate is None:
        return None
    if not isinstance(gate, dict) or set(gate) != GATE_KEYS:
        raise ValueError('Invalid reassignment keys')
    for key in GATE_KEYS - {'logit_gap_max', 'require_cross_view'}:
        if not isinstance(gate[key], (int, float)) or not 0 <= gate[key] <= 1:
            raise ValueError('Invalid reassignment threshold: ' + key)
    if not .5 <= gate['prob_min'] <= 1 or not 0 <= gate['logit_gap_max'] <= 10:
        raise ValueError('Invalid reassignment confidence/logit gate')
    if not isinstance(gate['require_cross_view'], bool):
        raise ValueError('Cross-view requirement must be boolean')
    return dict(gate)


def reassign_final(out, source_indices, candidates, probabilities, foreground, raw_logits, n_full, policy):
    """Reassign existing fused detections, then final class-aware NMS.

    Original XYXY is immutable. Each fused box uses its original anchor's ten
    calibrated probabilities/logits. Rerank penalty, foreground and coordinate
    voting are frozen; only the raw class and conditional-class score factors
    are replaced. Candidate anchors already discarded by base inference remain
    unavailable. Cross-view confirmation uses the other view's probabilities,
    never its GT or an annotation-derived class.
    """
    gate = checked_gate(policy['reassignment'])
    out = out.clone()
    audit = dict(input_boxes=len(out), output_boxes=len(out), proposed_switches=0, retained_switches=0, changes=[])
    if not len(out) or gate is None:
        return out, audit
    p = torch.as_tensor(candidates, dtype=torch.float32).reshape(-1, 6)
    logits = torch.as_tensor(raw_logits, dtype=torch.float32).reshape(-1, 10)
    probs = torch.as_tensor(probabilities, dtype=torch.float32).reshape(-1, 10).clamp(1e-5, 1-1e-5)
    fg = torch.as_tensor(foreground, dtype=torch.float32).reshape(-1)
    ids = torch.as_tensor(source_indices, dtype=torch.long)
    if len(logits) != len(p) or len(probs) != len(p) or len(fg) != len(p) or len(ids) != len(out):
        raise ValueError('Reassignment provenance/logit alignment changed')
    if not torch.isfinite(logits).all() or not torch.isfinite(probs).all():
        raise ValueError('Nonfinite reassignment evidence')
    old = out[:, 5].long()
    if not torch.equal(old, p[ids, 5].long()):
        raise ValueError('Original anchor class was lost')
    local = probs[ids]
    new_prob, new = local.max(1)
    own_prob = local[torch.arange(len(out)), old]
    raw = logits.sigmoid().clamp(1e-5, 1-1e-5)
    raw_new = raw[ids, new]; raw_old = raw[ids, old]
    gap = logits[ids, old] - logits[ids, new]
    mask = ((new != old) & (new_prob >= gate['prob_min']) &
            (new_prob-own_prob >= gate['margin_min']) & (fg[ids] >= gate['fg_min']) &
            (raw_new >= gate['raw_min']) & (gap <= gate['logit_gap_max']))
    cross_confirmed = torch.zeros(len(out), dtype=torch.bool)
    if gate['require_cross_view'] and mask.any():
        overlaps = box_iou(out[:, :4], p[:, :4])
        for j in torch.where(mask)[0].tolist():
            opposite = torch.arange(len(p)) >= n_full if ids[j] < n_full else torch.arange(len(p)) < n_full
            support = (opposite & (overlaps[j] >= gate['cross_iou']) &
                       (probs[:, new[j]] >= gate['cross_prob_min']) & (fg >= gate['fg_min']) &
                       (raw[:, new[j]] >= gate['raw_min']))
            cross_confirmed[j] = bool(support.any())
        mask &= cross_confirmed
    switched = torch.where(mask)[0]
    audit['proposed_switches'] = len(switched)
    if not len(switched):
        return out, audit
    # s_old contains old-class raw^((1-a_fg)*(1-a_cls)) and P_old^a_cls.
    # Replace both class factors, preserving its existing rerank/foreground terms.
    raw_power = (1-policy['fg_alpha'])*(1-policy['cls_alpha'])
    scale = (raw_new/raw_old).pow(raw_power)*(new_prob/own_prob).pow(policy['cls_alpha'])
    old_scores = out[:, 4].clone()
    out[switched, 4] = (out[switched, 4]*scale[switched]).clamp(0, 1)
    out[switched, 5] = new[switched].float()
    eligible = torch.where(out[:, 4] >= .20)[0]
    keep = eligible[batched_nms(out[eligible, :4], out[eligible, 4], out[eligible, 5].long(),
                               policy['nms_iou'])[:policy['max_det']]]
    retained = set(keep.tolist())
    for j in switched.tolist():
        if j not in retained:
            continue
        audit['changes'].append(dict(source_index=int(ids[j]), box=out[j, :4].tolist(),
                                    old_class=int(old[j]), new_class=int(new[j]),
                                    old_score=float(old_scores[j]), new_score=float(out[j, 4]),
                                    class_prob=float(new_prob[j]), old_class_prob=float(own_prob[j]),
                                    foreground=float(fg[ids[j]]), raw_new=float(raw_new[j]),
                                    logit_gap=float(gap[j]), cross_confirmed=bool(cross_confirmed[j])))
    audit['retained_switches'] = len(audit['changes'])
    audit['output_boxes'] = len(keep)
    return out[keep], audit


def audit_selected(prepared, policy):
    """GT-based analysis only AFTER a train candidate has been selected/locked."""
    from pipeline69_policy import apply_pipeline
    from diagnose_pipeline69 import official_pairs
    from ultralytics.utils.metrics import box_iou as metric_iou

    transitions = Counter(); outcomes = Counter()
    proposed = retained = base_tp = candidate_tp = 0
    examples = []
    for record in prepared:
        inputs = record['prediction']
        before = apply_pipeline(**inputs, policy={**policy, 'reassignment':None})
        after, details = apply_pipeline(**inputs, policy=policy, return_audit=True)
        gt = torch.as_tensor(record['gt_boxes'], dtype=torch.float32).reshape(-1, 4)
        cls = torch.as_tensor(record['gt_classes'], dtype=torch.long)
        for boxes, is_base in [(before, True), (after, False)]:
            overlaps = metric_iou(gt, boxes[:, :4]); same = cls[:, None] == boxes[None, :, 5].long()
            count = len(official_pairs(overlaps, same, .5))
            if is_base: base_tp += count
            else: candidate_tp += count
        proposed += details['proposed_switches']; retained += details['retained_switches']
        for change in details['changes']:
            box = torch.tensor(change['box']).reshape(1, 4)
            overlap = metric_iou(box, gt)[0]
            old_hit = bool(((overlap >= .5) & (cls == change['old_class'])).any())
            new_hit = bool(((overlap >= .5) & (cls == change['new_class'])).any())
            outcome = ('wrong_to_correct' if new_hit and not old_hit else
                       'correct_to_wrong' if old_hit and not new_hit else
                       'both_classes_overlap_GT' if old_hit and new_hit else 'neither_class_matches_GT')
            outcomes[outcome] += 1
            transitions[(change['old_class'], change['new_class'])] += 1
            if len(examples) < 100:
                examples.append(dict(image=record.get('image'), **change, outcome=outcome))
    return dict(images=len(prepared), proposed_switches=proposed, retained_switches=retained,
                baseline_TP50=base_tp, candidate_TP50=candidate_tp, delta_TP50=candidate_tp-base_tp,
                label_outcomes=dict(outcomes), transitions=[dict(old=a,new=b,count=n) for (a,b),n in transitions.most_common()],
                sample_changes=examples, coordinates_preserved=True, final_conf=.20,
                note='Label outcomes use independent same-class GT IoU>=.50, not unique-object TP; TP counts use the exact one-to-one AP matcher.')

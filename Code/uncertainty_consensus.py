"""Label-free full/crop disagreement experiment on frozen validation predictions.

Uncertainty is a heuristic over post-conf/post-NMS surviving class evidence, NOT
calibrated entropy of all detector logits. Ground truth is never passed to the
transformation. Fixed, predeclared thresholds; no fit or sweep on validation GT.
"""
import math
import torch
from torchvision.ops import box_iou, nms
from validate_sliced_hraf import merge_predictions

RECIPE = dict(cluster_iou=.75, uncertain_entropy=.5, consensus_min=.65,
              consensus_margin=.15, reliability_floor=.1, score_penalty=.5,
              conf=.20, final_iou=.50, max_det=300)


def entropy(p, active_classes):
    if active_classes < 2: return 0.
    return float(-(p * p.clamp(min=1e-12).log()).sum() / math.log(active_classes))


def transform(candidates, n_full, recipe=None):
    """Inputs only Nx6 detections plus known full/crop boundary, no GT or paths."""
    cfg = RECIPE if recipe is None else recipe
    p = candidates.detach().cpu().float().reshape(-1, 6)
    if not 0 <= n_full <= len(p): raise ValueError('Invalid full-image prefix')
    if len(p) and (not torch.isfinite(p).all() or (p[:, 5] < 0).any() or (p[:, 5] >= 10).any()):
        raise ValueError('Invalid candidate')
    rerank, relabel = p.clone(), p.clone()
    remaining = torch.argsort(p[:, 4], descending=True, stable=True)
    audit = []
    while len(remaining):
        anchor = int(remaining[0])
        near = box_iou(p[anchor:anchor + 1, :4], p[remaining, :4])[0] >= cfg['cluster_iou']
        near[0] = True  # Always advance, including a degenerate clipped box.
        group = remaining[near]; remaining = remaining[~near]
        full = group[group < n_full]; crop = group[group >= n_full]
        if not len(full) or not len(crop): continue
        evidence = torch.zeros(2, 10)
        for view, indices in enumerate([full, crop]):
            # Max per class per view family prevents repeated overlapping tiles
            # from counting as independent votes. Full/crop remain correlated.
            for c in p[indices, 5].long().unique():
                evidence[view, c] = p[indices[p[indices, 5].long() == c], 4].max()
        active = int((evidence.max(0).values > 0).sum())
        if active < 2: continue
        distributions = evidence / evidence.sum(1, keepdim=True).clamp(min=1e-12)
        u = entropy(distributions.mean(0), active)
        if u < cfg['uncertain_entropy']: continue
        view_entropy = torch.tensor([entropy(v, active) for v in distributions])
        reliability = (cfg['reliability_floor'] + 1 - view_entropy).clamp(min=cfg['reliability_floor']) * evidence.max(1).values
        pooled = (distributions * reliability[:, None]).sum(0) / reliability.sum().clamp(min=1e-12)
        order = pooled.argsort(descending=True); winner = int(order[0]); first, second = float(pooled[order[0]]), float(pooled[order[1]])
        cls = p[group, 5].long()
        rerank[group, 4] *= 1 - cfg['score_penalty'] * u * (1 - pooled[cls])
        can_relabel = first >= cfg['consensus_min'] and first - second >= cfg['consensus_margin']
        changed = group[p[group, 5].long() != winner] if can_relabel else group[:0]
        if len(changed):
            relabel[changed, 5] = winner
            relabel[changed, 4] *= first  # Reassigned rows receive a confidence penalty.
        audit.append(dict(anchor=anchor, candidates=group.tolist(), uncertainty=u,
                          full_evidence=evidence[0].tolist(), crop_evidence=evidence[1].tolist(),
                          consensus=pooled.tolist(), winner=winner,
                          relabeled_candidate_indices=changed.tolist()))

    def finish(rows):
        return merge_predictions(rows[rows[:, 4] >= cfg['conf']], cfg['final_iou'], cfg['max_det'])

    # This control tests whether any gain comes merely from suppressing multiple
    # labels for almost identical boxes, rather than the uncertainty calculation.
    cross_class = p[nms(p[:, :4], p[:, 4], cfg['cluster_iou'])] if len(p) else p
    result = dict(baseline=finish(p), uncertainty_rerank=finish(rerank),
                  uncertainty_relabel=finish(relabel), cross_class_nms_control=finish(cross_class))
    return result, audit

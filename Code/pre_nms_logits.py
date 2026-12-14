"""Attach exact pre-sigmoid class logits to surviving proposals without changing NMS."""
import torch
from ultralytics.utils import ops


class RawClassLogits:
    def __init__(self, head):
        if head.nc != 10 or head.training or head.export:
            raise ValueError('Requires the eval, non-export 10-class detector head')
        self.head=head;self.latest=None;self.calls=0
        self.handle=head.register_forward_hook(self._capture)

    def _capture(self, head, inputs, output):
        if not isinstance(output,(tuple,list)) or len(output)!=2 or not isinstance(output[1],list):
            raise RuntimeError('Raw detector feature maps are unavailable')
        maps=output[1]
        if len(maps)!=head.nl or any(x.shape[1]!=head.reg_max*4+10 for x in maps):
            raise RuntimeError('Unexpected detector class layout')
        self.latest=torch.cat([x[:,head.reg_max*4:].flatten(2) for x in maps],2).detach()
        self.calls+=1

    def take(self, predictions):
        decoded=predictions[0] if isinstance(predictions,(tuple,list)) else predictions
        logits=self.latest;self.latest=None
        if logits is None or decoded.ndim!=3 or decoded.shape[1]!=14 or logits.shape!=(decoded.shape[0],10,decoded.shape[2]):
            raise RuntimeError('Missing, stale or misaligned raw class logits')
        if not torch.isfinite(logits).all() or not torch.allclose(logits.sigmoid(),decoded[:,4:14],rtol=1e-5,atol=1e-7):
            raise RuntimeError('Raw logits do not match decoded class probabilities')
        return decoded,logits

    def close(self):
        self.handle.remove();self.latest=None


def nms_with_logits(decoded, logits, conf=.20, iou=.50, max_det=300, audit=False):
    """Use existing mask-payload support to carry 10 logits through exact NMS indices.

    NMS sees the original 10 sigmoid scores; the extra channels are opaque payload.
    The result is XYXY, score, class, raw_logit_0,...,raw_logit_9.
    """
    if decoded.shape[1]!=14 or logits.shape!=(decoded.shape[0],10,decoded.shape[2]):
        raise ValueError('Expected 10 aligned class channels')
    output=ops.non_max_suppression(torch.cat([decoded,logits],1),conf,iou,nc=10,
        multi_label=True,max_det=max_det,max_time_img=1.)
    if audit:
        plain=ops.non_max_suppression(decoded.clone(),conf,iou,nc=10,
            multi_label=True,max_det=max_det,max_time_img=1.)
        for enriched,reference in zip(output,plain):
            torch.testing.assert_close(enriched[:,:6],reference,rtol=0,atol=0)
    for rows in output:
        if rows.shape[1]!=16 or not torch.isfinite(rows).all():raise RuntimeError('Invalid enriched proposals')
        if len(rows):
            score=rows[:,6:].sigmoid()[torch.arange(len(rows),device=rows.device),rows[:,5].long()]
            torch.testing.assert_close(score,rows[:,4],rtol=1e-5,atol=1e-7)
    return output

"""Training-only crop selection. No validation annotations or prediction scores."""
import math
import random
import numpy as np


def select_window(boxes, width, height, side, mode, rng=random):
    """Return native xyxy window and audit data; fully enclose the chosen target.

    Small means sqrt(box area) <=64 pixels after full-frame resize to 1536.
    Object mode reserves 25% of crop samples for uniform background exposure.
    Every intersecting annotation is retained by the common label clipper.
    """
    if mode not in ('random', 'object'):
        raise ValueError(mode)
    cw, ch = min(side, width), min(side, height)
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = b * [width, height, width, height]
    full_scale = 1536 / max(width, height)
    candidates = []
    for i, (cx, cy, bw, bh) in enumerate(b):
        if bw <= 0 or bh <= 0 or math.sqrt(bw * bh) * full_scale > 64:
            continue
        mx, my = max(16., .25*bw), max(16., .25*bh)
        lo = np.maximum([cx-bw/2-mx, cy-bh/2-my], [0, 0])
        hi = np.minimum([cx+bw/2+mx, cy+bh/2+my], [width, height])
        xmin, xmax = max(0, math.ceil(hi[0]-cw)), min(width-cw, math.floor(lo[0]))
        ymin, ymax = max(0, math.ceil(hi[1]-ch)), min(height-ch, math.floor(lo[1]))
        if xmin <= xmax and ymin <= ymax:
            candidates.append((i, xmin, xmax, ymin, ymax))
    targeted = mode == 'object' and rng.random() < .75 and bool(candidates)
    if targeted:
        i, xmin, xmax, ymin, ymax = rng.choice(candidates)
        x, y = rng.randint(xmin, xmax), rng.randint(ymin, ymax)
    else:
        i = None
        x, y = rng.randint(0, width-cw), rng.randint(0, height-ch)
    return (x, y, x+cw, y+ch), dict(targeted=targeted, target_index=i, eligible=len(candidates))


def fragment_stats(boxes, window, width, height):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)*[width, height, width, height]
    wh = np.maximum(0, np.minimum(b[:, :2]+b[:, 2:]/2, window[2:])-
                    np.maximum(b[:, :2]-b[:, 2:]/2, window[:2]))
    fraction = wh.prod(1)/np.maximum(b[:, 2:].prod(1), 1e-12)
    visible = fraction > 0
    return dict(visible=int(visible.sum()), fragments_lt_half=int(((fraction < .5)&visible).sum()),
                complete=int((fraction >= 1-1e-6).sum()), empty=not bool(visible.any()))

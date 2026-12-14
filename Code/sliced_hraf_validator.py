"""Shared full-frame plus native-crop validator for inference and checkpoint selection."""


def make_sliced_validator(base, tile_size, options, counters, expected_counts=(548, 38759)):
    import time
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    from validate_sliced_hraf import tiles, restore_crop, merge_predictions
    args = options
    class SlicedValidator(base):
        def init_metrics(self, backend):
            super().init_metrics(backend)
            self.crop_backend = backend

        def _prepare_pred(self, pred, pbatch):
            return pred.clone() if tile_size else super()._prepare_pred(pred, pbatch)

        def crop_predict(self, path):
            # Read original pixels; do not crop the downscaled validation tensor.
            image = cv2.imread(path)
            if image is None:
                raise FileNotFoundError(path)
            h, w = image.shape[:2]
            coords = tiles(h, w, tile_size, args.overlap)
            letterbox = LetterBox((args.tile_imgsz, args.tile_imgsz), auto=False, scaleup=True)
            outputs = []
            for offset in range(0, len(coords), args.tile_batch):
                group = coords[offset:offset+args.tile_batch]
                crops = [image[y:y1, x:x1] for x, y, x1, y1 in group]
                padded = np.stack([letterbox(image=c) for c in crops])
                tensor = torch.from_numpy(np.ascontiguousarray(padded[..., ::-1].transpose(0, 3, 1, 2)))
                tensor = tensor.to(self.device).to(dtype=torch.float16 if self.args.half else torch.float32) / 255
                raw = self.crop_backend(tensor)
                preds = ops.non_max_suppression(raw, self.args.conf, self.args.iou, nc=self.nc, multi_label=True,
                                                max_det=self.args.max_det, max_time_img=1.)
                for pred, crop, (x, y, x1, y1) in zip(preds, crops, group):
                    pred = restore_crop(pred, tensor.shape[2:], crop.shape[:2], (x, y))
                    # Drop fragments touching an artificial crop edge; overlapping
                    # crops and the full frame still cover these objects.
                    keep = torch.ones(len(pred), dtype=torch.bool, device=pred.device)
                    if x > 0: keep &= pred[:, 0] > x+2
                    if y > 0: keep &= pred[:, 1] > y+2
                    if x1 < w: keep &= pred[:, 2] < x1-2
                    if y1 < h: keep &= pred[:, 3] < y1-2
                    outputs.append(pred[keep])
                counters['crop_count'] += len(group)
            return torch.cat(outputs, 0)

        def update_metrics(self, preds, batch):
            if tile_size:
                torch.cuda.synchronize()
                start = time.perf_counter()
                merged = []
                for si, pred in enumerate(preds):
                    pbatch = self._prepare_batch(si, batch)
                    full = super()._prepare_pred(pred, pbatch)
                    crop = self.crop_predict(batch['im_file'][si])
                    merged.append(merge_predictions(torch.cat([full, crop], 0), self.args.iou, self.args.max_det))
                preds = merged
                torch.cuda.synchronize()
                counters['cropped_seconds'] += time.perf_counter()-start
            counters['cap_reached_images'] += sum(len(p) == self.args.max_det for p in preds)
            super().update_metrics(preds, batch)

        def get_stats(self):
            stats = super().get_stats()
            counters.update(images=self.seen, instances=int(self.nt_per_class.sum()))
            if expected_counts is not None and (self.seen, int(self.nt_per_class.sum())) != expected_counts:
                raise RuntimeError(f'Unexpected validation coverage: {counters}')
            return stats
    return SlicedValidator

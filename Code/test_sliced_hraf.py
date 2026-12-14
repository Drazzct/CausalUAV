import unittest
import torch
from validate_sliced_hraf import tiles, starts, restore_crop, merge_predictions


class SlicedTests(unittest.TestCase):
    def test_full_coverage_and_unique_tiles(self):
        for h, w in [(300, 400), (1080, 1920), (1500, 2000), (2160, 3840)]:
            boxes = tiles(h, w, 768)
            mask = torch.zeros(h, w, dtype=torch.bool)
            self.assertEqual(len(boxes), len(set(boxes)))
            for x, y, x1, y1 in boxes:
                self.assertTrue(0 <= x < x1 <= w and 0 <= y < y1 <= h)
                mask[y:y1, x:x1] = True
            self.assertTrue(mask.all())

    def test_bad_geometry(self):
        for args in [(0, 768, .2), (100, 0, .2), (100, 768, 1)]:
            with self.assertRaises(ValueError): starts(*args)

    def test_padded_crop_translation(self):
        # 512x1024 crop becomes 768x1536 + 384 pixels top/bottom padding.
        pred = torch.tensor([[150., 459., 300., 609., .8, 2.]])
        expected = torch.tensor([[500., 250., 600., 350., .8, 2.]])
        restored = restore_crop(pred, (1536, 1536), (512, 1024), (400, 200))
        torch.testing.assert_close(restored, expected)
        self.assertEqual(float(pred[0, 0]), 150.)

    def test_class_aware_merge(self):
        pred = torch.tensor([[10.,10.,20.,20.,.9,0], [10.,10.,20.,20.,.8,0],
                             [10.,10.,20.,20.,.7,1], [30.,30.,40.,40.,.6,0]])
        result = merge_predictions(pred)
        torch.testing.assert_close(result, pred[[0,2,3]])
        self.assertEqual(len(merge_predictions(pred, max_det=2)), 2)
        self.assertEqual(tuple(merge_predictions(pred[:0]).shape), (0, 6))


if __name__ == '__main__': unittest.main()

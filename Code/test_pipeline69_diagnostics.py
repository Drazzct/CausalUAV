import unittest
from collections import Counter

import torch

from diagnose_pipeline69 import analyze_image, official_pairs


class DiagnosticTests(unittest.TestCase):
    def test_wrong_class_box_is_not_reported_as_missing_geometry(self):
        p = [[0, 0, 10, 10, .9, 7]]
        r = analyze_image(p, p, [[0, 0, 10, 10]], [6])
        self.assertEqual(r['gt'][0]['error'], 'wrong_class_nearby')
        self.assertEqual(r['gt'][0]['cache_error'], 'only_wrong_class_good_candidates')
        self.assertEqual(r['predictions'][0]['error'], 'classification')
        self.assertEqual(r['predictions'][0]['nearest_gt_class'], 6)

    def test_inaccurate_same_class_box_is_localization(self):
        p = [[5, 0, 15, 10, .9, 6]]
        r = analyze_image(p, p, [[0, 0, 10, 10]], [6])
        self.assertAlmostEqual(r['gt'][0]['best_final_iou'], 1 / 3, places=6)
        self.assertEqual(r['gt'][0]['error'], 'localization')
        self.assertEqual(r['gt'][0]['cache_error'], 'no_good_cached_box')
        self.assertEqual(r['predictions'][0]['error'], 'localization')

    def test_filtered_good_candidate_is_distinct_from_absent_candidate(self):
        gt = [[0, 0, 10, 10]]
        raw = [[0, 0, 10, 10, .2, 6]]
        recovered = analyze_image([], raw, gt, [6])
        absent = analyze_image([], [], gt, [6])
        self.assertEqual(recovered['gt'][0]['error'], 'no_nearby_box')
        self.assertEqual(recovered['gt'][0]['cache_error'], 'good_same_class_candidate_unrecovered')
        self.assertEqual(absent['gt'][0]['cache_error'], 'no_good_cached_box')

    def test_one_prediction_cannot_cover_two_targets_as_true_positives(self):
        p = [[0, 0, 10, 10, .9, 6]]
        r = analyze_image(p, p, [[0, 0, 10, 10], [1, 0, 11, 10]], [6, 6])
        self.assertEqual(Counter(x['error'] for x in r['gt']), Counter(correct=1, matching_competition=1))
        self.assertEqual(r['predictions'][0]['error'], 'true_positive')

    def test_duplicate_and_background_predictions_and_ignore_flags(self):
        p = [[0, 0, 10, 10, .9, 6], [0, 0, 10, 10, .8, 6], [50, 50, 60, 60, .7, 3]]
        r = analyze_image(p, p, [[0, 0, 10, 10]], [6], [[0, 0, 100, 100]])
        self.assertEqual(Counter(x['error'] for x in r['predictions']),
                         Counter(true_positive=1, duplicate=1, background=1))
        for row in r['predictions']:
            self.assertEqual(row['ignored_overlap_fp'], row['error'] != 'true_positive')

    def test_empty_ground_truth_and_prediction_sets(self):
        self.assertEqual(analyze_image([], [], [], []), dict(gt=[], predictions=[]))
        r = analyze_image([[0, 0, 10, 10, .8, 6]], [], [], [])
        self.assertEqual(r['predictions'][0]['error'], 'background')

    def test_matching_agrees_with_actual_ap_validator(self):
        from ultralytics.models.yolo.detect.val import DetectionValidator
        validator = DetectionValidator(args=dict(plots=False, conf=.20))
        for seed in range(10):
            torch.manual_seed(seed)
            overlap = torch.rand(6, 8)
            gt = torch.arange(6) % 3; pred = torch.arange(8) % 3
            pairs = official_pairs(overlap, gt[:, None] == pred[None], .5)
            actual = torch.zeros(8, dtype=torch.bool); actual[pairs[:, 1]] = True
            expected = validator.match_predictions(pred, gt, overlap)[:, 0]
            torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()

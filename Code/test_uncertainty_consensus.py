import inspect
import unittest
import torch
from uncertainty_consensus import transform
from validate_sliced_hraf import merge_predictions


class ConsensusTests(unittest.TestCase):
    def test_no_label_input_and_original_predictions_preserved(self):
        self.assertEqual(list(inspect.signature(transform).parameters), ['candidates', 'n_full', 'recipe'])
        p = torch.tensor([[0., 0., 10., 10., .8, 3], [0., 0., 10., 10., .7, 4]])
        before = p.clone(); result, _ = transform(p, 1)
        torch.testing.assert_close(p, before, atol=0, rtol=0)
        torch.testing.assert_close(result['baseline'], merge_predictions(p), atol=0, rtol=0)

    def test_same_class_and_single_view_are_unchanged(self):
        same = torch.tensor([[0., 0., 10., 10., .8, 3], [0., 0., 10., 10., .7, 3]])
        for p, n in [(same, 1), (same, 0), (same, 2), (same[:0], 0)]:
            result, audit = transform(p, n)
            self.assertEqual(audit, [])
            for key in ['uncertainty_rerank', 'uncertainty_relabel']:
                torch.testing.assert_close(result[key], result['baseline'], atol=0, rtol=0)

    def test_ambiguous_equal_views_do_not_relabel(self):
        p = torch.tensor([[0., 0., 10., 10., .8, 3], [0., 0., 10., 10., .8, 4]])
        result, audit = transform(p, 1)
        self.assertAlmostEqual(audit[0]['uncertainty'], 1.)
        self.assertEqual(audit[0]['relabeled_candidate_indices'], [])
        torch.testing.assert_close(result['uncertainty_relabel'], result['baseline'])

    def test_stronger_evidence_resolves_conflict_without_boosting_confidence(self):
        p = torch.tensor([[0., 0., 10., 10., .9, 3], [0., 0., 10., 10., .3, 4]])
        result, audit = transform(p, 1)
        self.assertEqual(audit[0]['winner'], 3)
        self.assertEqual(audit[0]['relabeled_candidate_indices'], [1])
        self.assertEqual(result['uncertainty_relabel'][:, 5].tolist(), [3.])
        self.assertLessEqual(float(result['uncertainty_relabel'][:, 4].max()), .90001)

    def test_repeating_crop_predictions_does_not_multiply_votes(self):
        p = torch.tensor([[0., 0., 10., 10., .9, 3], [0., 0., 10., 10., .3, 4]])
        _, first = transform(p, 1)
        _, repeated = transform(torch.cat([p, p[1:].repeat(10, 1)]), 1)
        self.assertEqual(first[0]['consensus'], repeated[0]['consensus'])

    def test_zero_area_clipped_box_terminates(self):
        p = torch.tensor([[0., 0., 0., 10., .8, 3]])
        result, audit = transform(p, 1)
        self.assertEqual(audit, [])
        torch.testing.assert_close(result['baseline'], p)


if __name__ == '__main__': unittest.main()

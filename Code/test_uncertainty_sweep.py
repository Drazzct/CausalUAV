import unittest
import torch
from uncertainty_consensus import RECIPE, transform
from uncertainty_sweep import prepare_groups, rerank, configurations
from validate_sliced_hraf import merge_predictions


class SweepTests(unittest.TestCase):
    def test_cached_grouping_equals_original_for_all_declared_recipes(self):
        # Conflicting classes in two overlapping view families, plus a distant object.
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[0.,0.,10.,10.,.35,4],[50.,50.,60.,60.,.8,2],
                        [1.,0.,11.,10.,.7,4],[1.,0.,11.,10.,.6,3],[50.,50.,60.,60.,.7,2]])
        before=p.clone()
        for config in configurations():
            cfg=config['recipe'];groups=prepare_groups(p,3,cfg['cluster_iou'])
            got,_=rerank(p,groups,cfg);expected,_=transform(p,3,cfg)
            torch.testing.assert_close(got,expected['uncertainty_rerank'],atol=0,rtol=0)
        torch.testing.assert_close(p,before,atol=0,rtol=0)

    def test_zero_penalty_is_original_and_does_not_relabel(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[0.,0.,10.,10.,.35,4]])
        groups=prepare_groups(p,1,.75)
        got,_=rerank(p,groups,{**RECIPE,'score_penalty':0.})
        torch.testing.assert_close(got,merge_predictions(p),atol=0,rtol=0)

    def test_empty_and_single_view(self):
        for p,n in [(torch.empty(0,6),0),(torch.tensor([[0.,0.,10.,10.,.9,3]]),1)]:
            groups=prepare_groups(p,n,.75);self.assertEqual(groups,[])
            got,_=rerank(p,groups,RECIPE);torch.testing.assert_close(got,p,atol=0,rtol=0)

    def test_penalty_cannot_raise_scores_or_change_boxes_classes(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[0.,0.,10.,10.,.35,4]])
        got,stats=rerank(p,prepare_groups(p,1,.75),RECIPE)
        self.assertGreater(stats['score_changed_rows'],0)
        for row in got:
            original=p[p[:,5]==row[5]][0]
            torch.testing.assert_close(row[:4],original[:4]);self.assertLessEqual(float(row[4]),float(original[4]))


if __name__=='__main__': unittest.main()

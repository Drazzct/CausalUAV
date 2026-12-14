import unittest
import torch
from uncertainty_sweep import prepare_groups,rerank
from uncertainty_variants import BASE,apply_variant,configurations
from validate_sliced_hraf import merge_predictions


class VariantTests(unittest.TestCase):
    def data(self):
        return torch.tensor([[0.,0.,10.,10.,.9,3],[0.,0.,10.,10.,.3,4]])

    def test_reference_is_exact_previous_rerank(self):
        p=self.data();groups=prepare_groups(p,1,.85)
        got,_=apply_variant(p,groups,BASE);expected,_=rerank(p,groups,BASE)
        torch.testing.assert_close(got,expected,atol=0,rtol=0)

    def test_protect_winner_retains_its_score(self):
        p=self.data();got,_=apply_variant(p,prepare_groups(p,1,.85),{**BASE,'policy':'protect_winner'})
        torch.testing.assert_close(got[got[:,5]==3,4],p[p[:,5]==3,4],atol=0,rtol=0)

    def test_zero_penalty_and_merge_only_control(self):
        p=self.data();groups=prepare_groups(p,1,.85)
        for cfg in [{**BASE,'score_penalty':0.},{**BASE,'use_rerank':False}]:
            got,_=apply_variant(p,groups,cfg);torch.testing.assert_close(got,merge_predictions(p),atol=0,rtol=0)

    def test_all_variants_do_not_boost_scores_or_change_class_boxes(self):
        p=self.data();before=p.clone()
        for config in configurations():
            cfg=config['recipe'];groups=prepare_groups(p,1,cfg['cluster_iou']);got,_=apply_variant(p,groups,cfg)
            for row in got:
                source=p[p[:,5]==row[5]][0]
                torch.testing.assert_close(row[:4],source[:4]);self.assertLessEqual(float(row[4]),float(source[4]))
        torch.testing.assert_close(p,before,atol=0,rtol=0)

    def test_empty_candidate_and_tied_winner(self):
        got,_=apply_variant(torch.empty(0,6),[],BASE);self.assertEqual(got.shape,(0,6))
        p=self.data();p[:,4]=.8
        got,_=apply_variant(p,prepare_groups(p,1,.85),{**BASE,'pool':'equal','policy':'protect_winner'})
        torch.testing.assert_close(got,merge_predictions(p),atol=0,rtol=0)


if __name__=='__main__':unittest.main()

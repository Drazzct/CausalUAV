import unittest

import torch

from class_reassignment import checked_gate, reassign_final, audit_selected
from pipeline69_policy import apply_pipeline, checked_policy


GATE = dict(prob_min=.85, margin_min=.4, fg_min=.8, raw_min=.05, logit_gap_max=2.,
            require_cross_view=False, cross_iou=.6, cross_prob_min=.7)


class ReassignmentTests(unittest.TestCase):
    def evidence(self, n=1):
        p = torch.tensor([[0., 0., 10., 10., .6, 3]] * n)
        probs = torch.full((n, 10), .05/8); probs[:, 3]=.05; probs[:, 4]=.9
        raw = torch.full((n, 10), .001); raw[:, 3]=.6; raw[:, 4]=.3
        return p, probs, torch.full((n,), .95), torch.logit(raw)

    def policy(self, **gate_changes):
        return checked_policy(dict(fg_alpha=.65, cls_alpha=.25, vote_alpha=0., max_det=1000,
                                   reassignment={**GATE, **gate_changes}))

    def test_confident_switch_preserves_geometry_and_inputs(self):
        p, probs, fg, logits = self.evidence(); out=p.clone(); out[:, 4]=.4
        saved=out.clone(); candidates=p.clone()
        actual, audit=reassign_final(out, [0], p, probs, fg, logits, 1, self.policy())
        self.assertEqual(int(actual[0, 5]),4)
        torch.testing.assert_close(actual[0,:4],out[0,:4],rtol=0,atol=0)
        torch.testing.assert_close(out,saved,rtol=0,atol=0)
        torch.testing.assert_close(p,candidates,rtol=0,atol=0)
        expected=.4*(.3/.6)**(.35*.75)*(.9/.05)**.25
        self.assertAlmostEqual(float(actual[0,4]),expected,places=6)
        self.assertEqual(audit['retained_switches'],1)

    def test_each_confidence_gate_can_veto_a_switch(self):
        p, probs, fg, logits=self.evidence()
        for veto in [dict(prob_min=.95),dict(margin_min=.9),dict(fg_min=.99),
                     dict(raw_min=.4),dict(logit_gap_max=.5)]:
            result,audit=reassign_final(p,[0],p,probs,fg,logits,1,self.policy(**veto))
            torch.testing.assert_close(result,p,rtol=0,atol=0)
            self.assertEqual(audit['proposed_switches'],0)

    def test_cross_view_requires_spatial_support_from_other_view(self):
        p,probs,fg,logits=self.evidence(2)
        policy=self.policy(require_cross_view=True)
        yes,audit=reassign_final(p[:1],[0],p,probs,fg,logits,1,policy)
        self.assertEqual(int(yes[0,5]),4);self.assertTrue(audit['changes'][0]['cross_confirmed'])
        no,audit=reassign_final(p[:1],[0],p,probs,fg,logits,2,policy)
        self.assertEqual(int(no[0,5]),3)
        far=p.clone();far[1,:4]+=50
        no,audit=reassign_final(p[:1],[0],far,probs,fg,logits,1,policy)
        self.assertEqual(int(no[0,5]),3)

    def test_new_class_nms_removes_duplicates(self):
        p,probs,fg,logits=self.evidence(2)
        p[1,5]=4;probs[1]=torch.full((10,),.1);probs[1,4]=.9
        logits[1,4]=torch.logit(torch.tensor(.9))
        result,audit=reassign_final(p,[0,1],p,probs,fg,logits,1,self.policy())
        self.assertEqual(len(result),1)
        self.assertEqual(int(result[0,5]),4)
        self.assertEqual(audit['proposed_switches'],1)

    def test_disabled_stage_is_exact_identity_and_missing_logits_fail_when_enabled(self):
        p,probs,fg,logits=self.evidence()
        inputs=dict(pred=p,base_scores=p[:,4],estimates=dict(foreground=fg,quality=torch.ones(1)*.7),
                    class_probabilities=probs,n_full=1,shape=(100,100))
        base=apply_pipeline(**inputs,policy=dict(fg_alpha=.65,vote_alpha=0.))
        repeated=apply_pipeline(**inputs,policy=dict(fg_alpha=.65,vote_alpha=0.,reassignment=None),raw_logits=logits)
        torch.testing.assert_close(base,repeated,rtol=0,atol=0)
        with self.assertRaises(ValueError):apply_pipeline(**inputs,policy=self.policy())
        switched,audit=apply_pipeline(**inputs,policy=self.policy(),raw_logits=logits,return_audit=True)
        torch.testing.assert_close(switched[:,:4],base[:,:4],rtol=0,atol=0)
        self.assertEqual(audit['retained_switches'],1)

    def test_provenance_uses_actual_anchor_not_output_row_number(self):
        p,probs,fg,logits=self.evidence(2)
        probs[0]=torch.full((10,),.1);probs[0,3]=.9
        result,audit=reassign_final(p[1:],[1],p,probs,fg,logits,1,self.policy())
        self.assertEqual(int(result[0,5]),4)
        self.assertEqual(audit['changes'][0]['source_index'],1)

    def test_ground_truth_audit_counts_real_gain_separately_from_label_outcomes(self):
        p,probs,fg,logits=self.evidence()
        prepared=[dict(prediction=dict(pred=p,base_scores=p[:,4],estimates=dict(foreground=fg,quality=torch.ones(1)*.7),
                                      class_probabilities=probs,n_full=1,shape=(100,100),raw_logits=logits),
                       gt_boxes=[[0,0,10,10]],gt_classes=[4],image='test-image')]
        audit=audit_selected(prepared,self.policy())
        self.assertEqual(audit['baseline_TP50'],0)
        self.assertEqual(audit['candidate_TP50'],1)
        self.assertEqual(audit['label_outcomes'],dict(wrong_to_correct=1))

    def test_gate_bounds_and_shapes(self):
        with self.assertRaises(ValueError):checked_gate({**GATE,'prob_min':.1})
        with self.assertRaises(ValueError):checked_gate({**GATE,'require_cross_view':1})
        with self.assertRaises(ValueError):checked_gate({**GATE,'GT_class':4})
        p,probs,fg,logits=self.evidence()
        with self.assertRaises(ValueError):reassign_final(p,[0],p,probs,fg,logits[:0],1,self.policy())


if __name__=='__main__':unittest.main()

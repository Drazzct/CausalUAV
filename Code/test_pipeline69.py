import unittest
import csv
import tempfile
from pathlib import Path
import numpy as np
import torch
from pipeline69_policy import apply_pipeline,checked_policy,stop_after_gain,DEFAULT_POLICY
from uncertainty_features import extract,NAMES
from uncertainty_variants import BASE
from class_logit_calibration import apply_class_calibration


class PipelineTests(unittest.TestCase):
    def test_reference_exactly_matches_692_pipeline(self):
        torch.manual_seed(2026)
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[1.,0.,11.,10.,.85,3],
                        [30.,0.,40.,10.,.8,4],[31.,0.,41.,10.,.7,4]])
        x,_,s=extract(p,1,(100,100),{**BASE,'full_prior':1.5})
        e=dict(foreground=torch.rand(4),classes=torch.ones(4,10)/10,quality=torch.rand(4))
        probs=torch.randn(4,10).softmax(1)
        for alpha in [0.,.1,.25,.5]:
            expected=apply_class_calibration(p,s,x,e,probs,1,(100,100),alpha)
            actual=apply_pipeline(p,s,e,probs,1,(100,100),dict(cls_alpha=alpha))
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_separate_geometry_is_independent_of_class_confidence(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[1.,0.,11.,10.,.85,3]])
        s=p[:,4];e=dict(foreground=torch.full((2,),.8),quality=torch.full((2,),.7))
        a=torch.full((2,10),.1);a[:,3]=torch.tensor([.95,.2])
        b=a.flip(0)
        pa=apply_pipeline(p,s,e,a,1,(100,100),dict(geometry='all_preclass'))
        pb=apply_pipeline(p,s,e,b,1,(100,100),dict(geometry='all_preclass'))
        torch.testing.assert_close(pa[:,:4],pb[:,:4],rtol=0,atol=0)
        self.assertNotEqual(float(pa[0,4]),float(pb[0,4]))

    def test_bounds_empty_and_stop_condition(self):
        with self.assertRaises(ValueError):checked_policy(dict(cls_alpha=1.1))
        with self.assertRaises(ValueError):checked_policy(dict(conf=.1))
        out=apply_pipeline([],torch.empty(0),{},torch.empty(0,10),0,(100,100),{})
        self.assertEqual(out.shape,(0,6))
        self.assertFalse(stop_after_gain(dict(AP50=.69220),dict(AP50=.6921668386),.01))
        self.assertTrue(stop_after_gain(dict(AP50=.69230),dict(AP50=.6921668386),.01))

    def test_configured_nms_and_max_det(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[3.,0.,13.,10.,.8,3]])
        e=dict(foreground=torch.full((2,),.9),quality=torch.full((2,),.7));probs=torch.ones(2,10)/10
        a=apply_pipeline(p,p[:,4],e,probs,2,(100,100),dict(cls_alpha=0.,vote_alpha=0.))
        b=apply_pipeline(p,p[:,4],e,probs,2,(100,100),dict(cls_alpha=0.,vote_alpha=0.,nms_iou=.6))
        c=apply_pipeline(p,p[:,4],e,probs,2,(100,100),dict(cls_alpha=0.,vote_alpha=0.,nms_iou=.6,max_det=1))
        self.assertEqual(len(a),1);self.assertEqual(len(b),2);self.assertEqual(len(c),1)

    def test_refit_normalization_uses_fit_rows_and_writes_both_models(self):
        from pipeline69_fit import fit_one
        x=torch.randn(32,46);t=torch.randn(16,46)+100.
        cfg=dict(seed=2026,epochs=1,batch=16,lr0=.001,lrf=.1,weight_decay=.0001)
        fg=torch.tensor([0.,1.]*16);cls=torch.arange(32)%10;q=torch.rand(32)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with (root/'history.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=['kind','epoch','fit_loss','tune_loss']);writer.writeheader()
                spec=fit_one('foreground_quality',x,[fg,cls,q],t,[fg[:16],cls[:16],q[:16]],cfg,root/'fg.pt','test-source',writer,stream)
                payload=torch.load(spec['path'],weights_only=True)
                torch.testing.assert_close(payload['mean'],x.mean(0),rtol=0,atol=0)
                self.assertEqual(payload['source_sha256'],'test-source')
                raw=torch.randn(32,56)
                spec=fit_one('class_logits',raw,[cls],raw[:16],[cls[:16]],cfg,root/'cls.pt','test-source',writer,stream)
                self.assertTrue(Path(spec['path']).is_file())


if __name__=='__main__':unittest.main()

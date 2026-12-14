import inspect
import unittest
import numpy as np
import torch
from uncertainty_features import extract,targets,finish,apply_policy,partition,NAMES
from uncertainty_calibrator import Calibrator,objective,predict
from uncertainty_variants import BASE,apply_variant

RECIPE={**BASE,'full_prior':1.5}


def estimates(n):return dict(foreground=torch.full((n,),.9),classes=torch.full((n,10),.1),quality=torch.full((n,),.7))


class UncertaintyTests(unittest.TestCase):
    def test_prediction_only_features_and_exact_reference(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[0.,0.,10.,10.,.35,4]])
        self.assertEqual(list(inspect.signature(extract).parameters),['candidates','n_full','shape','recipe'])
        features,groups,scores=extract(p,1,(100,100),RECIPE)
        self.assertEqual(features.shape,(2,len(NAMES)))
        got=apply_policy(p,scores,features,estimates(2),1,(100,100),{})
        expected,_=apply_variant(p,groups,RECIPE);torch.testing.assert_close(got,expected,atol=0,rtol=0)
        self.assertTrue(np.isfinite(features).all());self.assertGreater(features[0,9],0)

    def test_group_split_and_target_ignore(self):
        self.assertEqual(partition('/train/0001_00000_a.jpg'),partition('/other/0001_99999_b.jpg'))
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[20.,20.,30.,30.,.8,4]])
        fg,cls,q,valid=targets(p,[[0.,0.,10.,10.]],[4],[[20.,20.,30.,30.]])
        self.assertEqual(fg.tolist(),[1.,0.]);self.assertEqual(int(cls[0]),4);self.assertEqual(float(q[0]),0)
        self.assertEqual(valid.tolist(),[True,False])

    def test_background_probability_reduces_false_object_score(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3]])
        x,_,s=extract(p,1,(100,100),RECIPE);e=estimates(1);e['foreground'][0]=.01
        out=apply_policy(p,s,x,e,1,(100,100),dict(fg_alpha=.25))
        self.assertLess(float(out[0,4]),.9);torch.testing.assert_close(out[0,:4],p[0,:4]);self.assertEqual(int(out[0,5]),3)

    def test_localization_vote_prefers_more_reliable_cross_view(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[1.,0.,11.,10.,.85,3]])
        x,_,s=extract(p,1,(100,100),RECIPE);e=estimates(2);e['quality']=torch.tensor([.1,.95])
        out=apply_policy(p,s,x,e,1,(100,100),dict(vote_alpha=.5))
        self.assertEqual(len(out),1);self.assertGreater(float(out[0,0]),.2);self.assertLess(float(out[0,0]),1.)
        self.assertAlmostEqual(float(out[0,4]),.9,places=6)

    def test_bounded_adaptive_nms_has_observable_effect(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[3.,0.,13.,10.,.8,3]])
        q=torch.full((2,),.01)
        plain,_=finish(p,p[:,4],q,{})
        adaptive,_=finish(p,p[:,4],q,dict(nms_delta=.10))
        self.assertEqual(len(plain),1);self.assertEqual(len(adaptive),2)

    def test_joint_foreground_vote_changes_scores_and_coordinates_without_relabel(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[1.,0.,11.,10.,.85,3]])
        x,_,s=extract(p,1,(100,100),RECIPE);e=estimates(2)
        e['foreground']=torch.tensor([.3,.3]);e['quality']=torch.tensor([.1,.95])
        foreground=apply_policy(p,s,x,e,1,(100,100),dict(fg_alpha=.25))
        joint=apply_policy(p,s,x,e,1,(100,100),dict(fg_alpha=.25,vote_alpha=.5))
        self.assertEqual(len(joint),1)
        torch.testing.assert_close(joint[:,4:],foreground[:,4:])
        self.assertLess(float(joint[0,4]),.9)
        self.assertGreater(float(joint[0,0]),float(foreground[0,0]))
        self.assertLessEqual(float(joint[0,0]),.5)

    def test_empty_candidates(self):
        x,g,s=extract([],0,(100,100),RECIPE)
        self.assertEqual(x.shape,(0,len(NAMES)))
        out=apply_policy([],s,x,estimates(0),0,(100,100),dict(vote_alpha=.5,nms_delta=.1))
        self.assertEqual(out.shape,(0,6))

    def test_calibrator_gradients_and_probability_shapes(self):
        torch.manual_seed(2026);model=Calibrator(len(NAMES));x=torch.randn(12,len(NAMES))
        fg=torch.tensor([1.,0.]*6);cls=torch.arange(12)%10;q=torch.linspace(0,1,12)
        loss,_=objective(model(x),fg,cls,q);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        result=predict(model,x,np.zeros(len(NAMES),np.float32),np.ones(len(NAMES),np.float32))
        self.assertEqual(result['classes'].shape,(12,10));torch.testing.assert_close(result['classes'].sum(1),torch.ones(12))
        self.assertTrue(((result['quality']>0)&(result['quality']<1)).all())


if __name__=='__main__':unittest.main()

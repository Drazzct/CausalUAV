import unittest
import numpy as np
import torch
from ultralytics.nn.modules.head import WorldDetect
from pre_nms_logits import RawClassLogits,nms_with_logits
from class_logit_calibration import class_features,ClassCalibrator,predict_classes,apply_class_calibration
from uncertainty_features import NAMES,extract,apply_policy
from uncertainty_variants import BASE
from validate_sliced_hraf import restore_crop


class LogitTests(unittest.TestCase):
    def test_payload_preserves_other_classes_and_multi_label_alignment(self):
        logits=torch.full((1,10,3),-8.)
        logits[0,0,0]=2.;logits[0,1,0]=-2.;logits[0,2,1]=2.;logits[0,3,1]=1.;logits[0,4,2]=100.
        boxes=torch.tensor([[[5.,25.,45.],[5.,25.,45.],[10.,10.,10.],[10.,10.,10.]]])
        decoded=torch.cat([boxes,logits.sigmoid()],1)
        result=nms_with_logits(decoded,logits,audit=True)[0]
        row=result[result[:,5]==0][0]
        torch.testing.assert_close(row[6:],logits[0,:,0],rtol=0,atol=0)
        self.assertLess(float(row[7].sigmoid()),.20)
        self.assertEqual(float(result[result[:,5]==4][0,10]),100.)
        a=result[result[:,5]==2][0];b=result[result[:,5]==3][0]
        torch.testing.assert_close(a[6:],b[6:],rtol=0,atol=0)

    def test_real_world_detect_hook_and_stale_capture_rejected(self):
        head=WorldDetect(nc=10,embed=16,ch=(8,8,8,8)).eval()
        head.stride=torch.tensor([4.,8.,16.,32.]);capture=RawClassLogits(head)
        try:
            with torch.no_grad():output=head([torch.randn(1,8,k,k) for k in [8,4,2,1]],torch.randn(1,10,16))
            decoded,logits=capture.take(output)
            torch.testing.assert_close(logits.sigmoid(),decoded[:,4:14])
            with self.assertRaises(RuntimeError):capture.take(output)
            nms_with_logits(decoded,logits,audit=True)
        finally:capture.close()

    def test_crop_restoration_keeps_logits_exact(self):
        row=torch.tensor([[10.,10.,20.,20.,.7,1]+[float(i-5) for i in range(10)]])
        restored=restore_crop(row,(100,100),(50,50),(30,40))
        torch.testing.assert_close(restored[:,4:],row[:,4:],rtol=0,atol=0)

    def test_control_masks_only_new_information(self):
        x=np.zeros((2,len(NAMES)),np.float32);logits=np.arange(20,dtype=np.float32).reshape(2,10)
        rich=class_features(x,logits,True);control=class_features(x,logits,False)
        self.assertEqual(rich.shape,control.shape)
        np.testing.assert_equal(rich[:,:46],control[:,:46]);np.testing.assert_equal(control[:,46:],0)
        np.testing.assert_equal(rich[:,46:],logits)
        model=ClassCalibrator();z=torch.from_numpy(rich);loss=torch.nn.functional.cross_entropy(model(z),torch.tensor([0,1]))
        loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        probabilities=predict_classes(model,z,torch.zeros(56),torch.ones(56))
        torch.testing.assert_close(probabilities.sum(1),torch.ones(2))

    def test_identity_reproduces_foreground_vote(self):
        p=torch.tensor([[0.,0.,10.,10.,.9,3],[1.,0.,11.,10.,.85,3]])
        x,_,scores=extract(p,1,(100,100),{**BASE,'full_prior':1.5})
        e=dict(foreground=torch.full((2,),.8),classes=torch.full((2,10),.1),quality=torch.full((2,),.7))
        expected=apply_policy(p,scores,x,e,1,(100,100),dict(fg_alpha=.25,vote_alpha=.5))
        got=apply_class_calibration(p,scores,x,e,torch.full((2,10),.1),1,(100,100),0.)
        torch.testing.assert_close(got,expected,rtol=0,atol=0)
        self.assertEqual(float(x[0,9]),0.)


if __name__=='__main__':unittest.main()

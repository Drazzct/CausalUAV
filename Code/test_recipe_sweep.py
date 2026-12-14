import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sweep_common import PROFILES, recipe
from train_recipe_sweep import SweepTrainer
from ultralytics.utils.wiou_state import WIoUState
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from unittest.mock import patch


class RecipeSweepTests(unittest.TestCase):
    def test_five_recipes_have_only_declared_differences(self):
        baseline=recipe('B','/tmp/sweep-test')
        expected={'A':{'warmup_bias_lr'},'B':set(),'C':{'mixup'},'D':{'lr0'},'E':{'lr0'}}
        for letter in PROFILES:
            candidate=recipe(letter,'/tmp/sweep-test')
            self.assertEqual({key for key in candidate if candidate[key]!=baseline[key]},expected[letter])
            self.assertEqual(candidate['epochs'],75);self.assertEqual(candidate['batch'],8)
            self.assertEqual(candidate['nbs']//candidate['batch'],8)
            self.assertEqual(candidate['conf'],.2);self.assertEqual(candidate['iou'],.5)

    def test_preflight_keeps_same_model_and_optimizer_recipe(self):
        a=recipe('A','/tmp/sweep-test');b=recipe('A','/tmp/sweep-test',True)
        self.assertEqual({k for k in a if a[k]!=b[k]},{'name','batch','device','workers'})

    def test_bad_gradients_never_update_weights_or_ema(self):
        trainer=object.__new__(SweepTrainer);trainer.model=torch.nn.Linear(1,1)
        trainer.optimizer=torch.optim.AdamW(trainer.model.parameters(),lr=.001)
        trainer.ema=SimpleNamespace(update=lambda m:self.fail('EMA must not update'))
        trainer.epoch=0;before={k:v.clone() for k,v in trainer.model.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            trainer.save_dir=Path(temp)
            for p in trainer.model.parameters():p.grad=torch.full_like(p,float('nan'))
            with self.assertRaisesRegex(RuntimeError,'gradient norm'):trainer.optimizer_step()
        for k,v in before.items():torch.testing.assert_close(trainer.model.state_dict()[k],v,rtol=0,atol=0)

    def test_nonfinite_wiou_is_rejected_without_poisoning_state(self):
        state=WIoUState();before=state.mean.clone()
        with self.assertRaises(RuntimeError):state.update(torch.tensor([.2,float('inf')]),True)
        torch.testing.assert_close(state.mean,before,rtol=0,atol=0)
        self.assertEqual(int(state.updates),0)

    def test_validation_does_not_update_wiou(self):
        state=WIoUState().eval();state.update(torch.tensor([.9]),True)
        self.assertEqual(float(state.mean),1.);self.assertEqual(int(state.updates),0)
        state.half();self.assertEqual(state.mean.dtype,torch.float32)

    def test_fp32_loss_keeps_half_pixel_p2_geometry_under_bf16(self):
        model=torch.nn.Module();model.register_parameter('probe',torch.nn.Parameter(torch.zeros(())))
        model.model=[SimpleNamespace(stride=torch.tensor([4.,8.,16.,32.]),nc=10,reg_max=16)]
        model.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5);model.wiou_state=WIoUState().eval()
        model.fp32_loss_geometry=True;criterion=v8DetectionLoss(model)
        predictions=[torch.randn(2,74,1,width,dtype=torch.bfloat16,requires_grad=True) for width in [384,192,96,48]]
        batch=dict(batch_idx=torch.tensor([0,1]),cls=torch.tensor([[1.],[3.]]),bboxes=torch.tensor([[.5,.5,.1,.5],[.8,.5,.1,.5]]))
        anchors=[]
        def capture(*a,**kw):
            result=make_anchors(*a,**kw);anchors.append(result[0]);return result
        with patch('ultralytics.utils.loss.make_anchors',side_effect=capture):
            with torch.autocast('cpu',dtype=torch.bfloat16):loss,items=criterion(predictions,batch)
        self.assertEqual(anchors[0].dtype,torch.float32);self.assertEqual(float(anchors[0][128,0]),128.5)
        self.assertEqual(float(anchors[0][383,0]),383.5);self.assertTrue(torch.isfinite(loss))
        loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in predictions))

    def test_rejected_reassignment_is_disabled_in_shared_policy(self):
        import json
        cfg=json.loads((Path(__file__).resolve().parent/'uncertainty_template.json').read_text())
        self.assertIsNone(cfg['reference_policy']['reassignment'])
        self.assertEqual(cfg['reference_policy']['fg_alpha'],.65)
        self.assertEqual(cfg['reference_policy']['max_det'],1000)


if __name__=='__main__':unittest.main()

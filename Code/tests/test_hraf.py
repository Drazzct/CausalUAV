"""Check dynamic-kernel mathematics, gradients and production World-model integration."""
import copy
from pathlib import Path
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from ultralytics import YOLOWorld
from ultralytics.nn.modules.hraf import FeatureAggregatedUpsample, HRAF

CODE = Path(__file__).resolve().parents[1]


class HRAFTests(unittest.TestCase):
    def test_dynamic_kernel_matches_explicit_high_resolution_reference(self):
        torch.manual_seed(0)
        up = FeatureAggregatedUpsample(8).eval()
        feature = torch.randn(2, 8, 5, 7, requires_grad=True)
        actual = up(feature)
        logits = up.kernel_encoder(up.compress(feature))
        weights = F.pixel_shuffle(logits, 2).float().softmax(dim=1)
        neighborhoods = F.unfold(feature, 3, padding=1).reshape(2, 8, 9, 5, 7)
        reference = sum(F.interpolate(neighborhoods[:, :, i], scale_factor=2, mode="nearest")
                        * weights[:, i:i + 1] for i in range(9))
        torch.testing.assert_close(actual, reference)
        actual.square().mean().backward()
        for parameter in (feature, up.kernel_encoder.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_semantic_refinement_fusion_gradients_and_checkpoint_roundtrip(self):
        torch.manual_seed(1)
        fusion = HRAF(16, 8, 8).eval()
        coarse = torch.randn(2, 16, 5, 7, requires_grad=True)
        detail = torch.randn(2, 8, 10, 14, requires_grad=True)
        output = fusion([coarse, detail])
        self.assertEqual(output.shape, (2, 8, 10, 14))
        output.square().mean().backward()
        for value in [coarse, detail, *fusion.parameters()]:
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0)
        rebuilt = HRAF(16, 8, 8).eval()
        rebuilt.load_state_dict(copy.deepcopy(fusion.state_dict()))
        torch.testing.assert_close(output, rebuilt([coarse, detail]), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fusion([coarse, detail[:, :, :-1]])

    def test_x_yaml_preserves_original_causal_branches_and_pretrained_transfer(self):
        torch.manual_seed(0)
        baseline = YOLOWorld(str(CODE / 'ultralytics/cfg/models/v8/yolov8x-worldv2.yaml')).model.eval()
        target = YOLOWorld(str(CODE / 'ultralytics/cfg/models/v8/yolov8x-worldv2-hraf-p2.yaml')).model.eval()
        target.load(baseline, verbose=False)
        self.assertEqual(target.stride.tolist(), [4, 8, 16, 32])
        self.assertEqual(target.model[-1].f, [24, 15, 18, 21])
        self.assertIsInstance(target.model[22], HRAF)
        self.assertIsInstance(target.model[23], nn.Identity)
        self.assertEqual(target.model[22].channels, 160)
        self.assertEqual(target.model[15].feature_interaction.gate_mode, 'on')
        self.assertEqual(target.p2_transfer_report['transferred_parameters'],
                         sum(p.numel() for p in baseline.parameters()))
        target.confunder = baseline.confunder.clone()
        image, text = torch.rand(1, 3, 64, 96), torch.rand(1, 10, 512)
        with torch.no_grad():
            old = baseline.predict(image, txt_feats=text)[1]
            new = target.predict(image, txt_feats=text)[1]
        self.assertEqual([x.shape[-2:] for x in new], [(16,24),(8,12),(4,6),(2,3)])
        for a,b in zip(old,new[1:]):
            torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

"""HRCD-1 CPU source integration tests, no training or optional package installs.

Actual YAML loader/parser, full backbone/neck, stride initialization, WorldModel,
WorldDetect, causal modules, loss/assignment and EMA execute unchanged. Optional
imports and UNUSED parser choices are isolated. Full package, CLIP, dataset,
CUDA, torchvision NMS and production checkpoint-file loading remain unverified.
"""
import argparse
import ast
import builtins
import contextlib
import copy
import io
import math
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
import yaml

CODE = Path(__file__).resolve().parents[1]
PACKAGE = CODE / "ultralytics"
MODULE = types.ModuleType("hrcd1_production_source")
sys.modules[MODULE.__name__] = MODULE
NS = MODULE.__dict__
NS.update(torch=torch, nn=nn, F=F, math=math, copy=copy, deepcopy=copy.deepcopy,
          Path=Path, re=re, contextlib=contextlib, TORCH_1_10=True, RANK=-1,
          LOGGER=types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
          colorstr=lambda *a: str(a[-1]))


def load(relative, names):
    path = PACKAGE / relative
    nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), NS)


load("nn/modules/conv.py", {"autopad", "Conv", "DWConv", "Concat"})
load("nn/modules/block.py", {"DFL", "Bottleneck", "C2f", "SPPF", "MaxSigmoidAttnBlock",
                            "FeatureInteraction", "ReliabilityHead", "GatedCausalRefinement",
                            "TextFeatureEnhancer", "C2fAttn", "select_top_k_pixels",
                            "ContrastiveHead", "BNContrastiveHead"})
load("utils/ops.py", {"empty_like", "xywh2xyxy", "make_divisible"})
load("utils/metrics.py", {"WIoU_Scale", "bbox_iou"})
load("utils/tal.py", {"TaskAlignedAssigner", "make_anchors", "dist2bbox", "bbox2dist"})
load("utils/loss.py", {"DFLoss", "BboxLoss", "v8DetectionLoss"})
load("nn/modules/head.py", {"Detect", "WorldDetect"})
load("utils/torch_utils.py", {"initialize_weights", "intersect_dicts", "is_parallel", "de_parallel", "copy_attr", "ModelEMA"})
load("nn/tasks.py", {"BaseModel", "DetectionModel", "WorldModel", "parse_model", "yaml_model_load", "guess_model_scale"})
load("utils/p2_transfer.py", {"transfer_p2_weights"})

# These parser choices are never instantiated; all executed layer classes above are real.
parser = ast.parse((PACKAGE / "nn/tasks.py").read_text(encoding="utf-8"))
function = next(n for n in parser.body if isinstance(n, ast.FunctionDef) and n.name == "parse_model")
for node in ast.walk(function):
    if isinstance(node, ast.Name) and node.id[:1].isupper() and node.id not in NS and not hasattr(builtins, node.id):
        NS[node.id] = type(node.id, (nn.Module,), {})
NS["check_yaml"] = lambda path, hard=True: str(path) if Path(path).is_file() else ("" if not hard else (_ for _ in ()).throw(FileNotFoundError(path)))
NS["yaml_load"] = lambda path: yaml.safe_load(Path(path).read_text(encoding="utf-8"))
NS["model_info"] = lambda *a, **k: None
NS["v10Detect"] = type("UnusedV10Detect", (nn.Module,), {})
WorldModel, C2fAttn = NS["WorldModel"], NS["C2fAttn"]


@contextlib.contextmanager
def transfer_imports():
    modules = {}
    for name in ("ultralytics.nn.modules.head", "ultralytics.utils.p2_transfer"):
        module = types.ModuleType(name)
        module.WorldDetect = NS["WorldDetect"]
        module.transfer_p2_weights = NS["transfer_p2_weights"]
        modules[name] = module
    with patch.dict(sys.modules, modules):
        yield


def make_model(p2=True):
    name = "yolov8s-worldv2-p2.yaml" if p2 else "yolov8s-worldv2.yaml"
    return WorldModel(str(PACKAGE / "cfg/models/v8" / name), nc=10, verbose=False)


def data(empty=False):
    return dict(img=torch.rand(2, 3, 64, 96), txt_feats=F.normalize(torch.rand(2, 10, 512), dim=-1),
                bboxes=torch.empty(0, 4) if empty else torch.tensor([[.3, .4, .04, .06], [.7, .6, .2, .2]]),
                batch_idx=torch.empty(0) if empty else torch.tensor([0., 1.]),
                cls=torch.empty(0, 1) if empty else torch.tensor([[1.], [3.]]))


class HRCD1Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_full_yaml_construction_and_unchanged_causal_configuration(self):
        model = make_model()
        baseline = make_model(False)
        self.assertEqual(model.yaml["backbone"], baseline.yaml["backbone"])
        self.assertEqual(model.yaml["head"][:12], baseline.yaml["head"][:12])
        self.assertEqual(model.model[-1].f, [24, 15, 18, 21])
        self.assertEqual(model.stride.tolist(), [4, 8, 16, 32])
        self.assertEqual(baseline.stride.tolist(), [8, 16, 32])
        self.assertEqual([i for i, m in enumerate(model.model) if isinstance(m, C2fAttn)], [15])
        causal = model.model[15]
        self.assertEqual(causal.feature_interaction.gate_mode, "on")
        self.assertFalse(causal.freeze_memory)
        self.assertFalse(hasattr(causal, "center_head"))
        self.assertFalse(hasattr(model, "ocr2a_mode"))
        source = (PACKAGE / "nn/modules/block.py").read_text(encoding="utf-8")
        self.assertIn("select_top_k_pixels(score, k_ratio=0.007)", source)
        self.assertNotIn("select_spatially_diverse", source)

    def test_four_scale_training_output_batch_and_non_square(self):
        model = make_model().eval()
        model.model[-1].train()
        with torch.no_grad():
            predictions = model.predict(data()["img"], txt_feats=data()["txt_feats"])
        self.assertEqual([tuple(x.shape) for x in predictions],
                         [(2, 74, 16, 24), (2, 74, 8, 12), (2, 74, 4, 6), (2, 74, 2, 3)])

    def test_semantic_transfer_preserves_all_original_parameters_and_outputs(self):
        source, target = make_model(False).eval(), make_model().eval()
        p2_before = {k: v.clone() for k, v in target.state_dict().items()
                     if k.startswith("model.24.") or k.startswith(tuple(f"model.25.{b}.0." for b in ("cv2", "cv3", "cv4")))}
        with transfer_imports():
            target.load(source, verbose=False)
        report = target.p2_transfer_report
        self.assertEqual(report["transferred_parameters"], sum(p.numel() for p in source.parameters()))
        for destination, origin in report["transferred"].items():
            self.assertTrue(torch.equal(target.state_dict()[destination], source.state_dict()[origin]), destination)
        for key, value in p2_before.items():
            self.assertTrue(torch.equal(target.state_dict()[key], value), key)
        target.confunder = source.confunder.clone()
        batch = data()
        with torch.no_grad():
            old, new = source.predict(batch["img"], txt_feats=batch["txt_feats"]), target.predict(batch["img"], txt_feats=batch["txt_feats"])
        for a, b in zip(old[1], new[1][1:]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(source.model[-1].cv3[0][0].conv.out_channels, target.model[-1].cv3[1][0].conv.out_channels)
        self.assertTrue(torch.equal(target.model[-1].cv2[0][-1].bias, torch.ones(64)))
        self.assertGreater(target.model[24].cv1.conv.weight.std().item(), 0)
        self.assertEqual(target.model[-1].cv4[0].bias.item(), -10.)
        self.assertEqual(target.model[-1].cv4[0].logit_scale.item(), -1.)
        self.assertTrue(torch.equal(target.model[-1].cv4[0].norm.weight, torch.ones(512)))

    def test_four_scale_loss_dfl_assignment_and_p2_gradients(self):
        model = make_model().eval()  # Disable memory updates for repeated CPU diagnostic backward.
        model.model[-1].train()
        model.args = types.SimpleNamespace(box=7.5, cls=.5, dfl=1.5)
        batch = data()
        predictions = model.predict(batch["img"], txt_feats=batch["txt_feats"])
        predictions[0].retain_grad()
        loss, items = model.loss(batch, predictions)
        self.assertEqual(len(items), 3)
        self.assertTrue(torch.isfinite(items).all())
        self.assertGreater(items[2].item(), 0)
        loss.backward()
        for value in (predictions[0].grad, model.model[24].cv1.conv.weight.grad, model.model[-1].cv3[0][0].conv.weight.grad):
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.abs().sum().item(), 0)
        empty_loss, _ = model.loss(data(True))
        self.assertTrue(torch.isfinite(empty_loss))

    def test_decode_anchor_order_and_checkpoint_ema(self):
        model = make_model().eval()
        with torch.no_grad():
            prediction, raw = model.predict(data()["img"])
        self.assertEqual(prediction.shape, (2, 14, 510))
        self.assertTrue(torch.isfinite(prediction).all())
        head = model.model[-1]
        self.assertEqual(head.anchors.shape, (2, 510))
        self.assertEqual(head.strides[0, [0, 383, 384, 479, 480, 503, 504, 509]].tolist(), [4, 4, 8, 8, 16, 16, 32, 32])
        ema = NS["ModelEMA"](model)
        ema.update(model)
        buffer = io.BytesIO()
        torch.save({"ema": copy.deepcopy(ema.ema).half()}, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=False)["ema"].float().eval()
        self.assertEqual(restored.stride.tolist(), [4, 8, 16, 32])
        self.assertEqual(restored.model[-1].nl, 4)
        with torch.no_grad():
            self.assertEqual(restored.predict(data()["img"])[0].shape, (2, 14, 510))
        rebuilt = make_model()
        rebuilt.load(restored, verbose=False)
        for k, v in rebuilt.state_dict().items():
            self.assertTrue(torch.equal(v, restored.state_dict()[k]), k)

    def test_transfer_rejects_wrong_feature_semantics(self):
        old, new = make_model(False), make_model()
        old.model[-1].f = [18, 15, 21]
        with transfer_imports(), self.assertRaises(ValueError):
            new.load(old, verbose=False)
        old = make_model()
        old.model[-1].f = [15, 24, 18, 21]
        with self.assertRaises(ValueError):
            new.load(old, verbose=False)

    def test_decode_coordinates_use_each_levels_own_stride(self):
        model = make_model().eval()
        for branch in model.model[-1].cv2:
            nn.init.zeros_(branch[-1].weight)
            nn.init.ones_(branch[-1].bias)
        with torch.no_grad():
            decoded = model.predict(data()["img"])[0]
        for offset, stride in ((0, 4), (384, 8), (480, 16), (504, 32)):
            torch.testing.assert_close(decoded[0, :4, offset], torch.tensor([stride / 2, stride / 2, 15 * stride, 15 * stride], dtype=torch.float32))
    def test_incompatible_source_modules_are_reported_not_shape_matched(self):
        old, new = make_model(False), make_model()
        # Same tensor layout but different module semantics must not be copied.
        class DifferentC2f(NS["C2f"]):
            pass

        old.model[12].__class__ = DifferentC2f
        before = new.model[12].cv1.conv.weight.clone()
        with transfer_imports():
            new.load(old, verbose=False)
        self.assertTrue(torch.equal(new.model[12].cv1.conv.weight, before))
        self.assertIn("source module type", new.p2_transfer_report["initialized"]["model.12.cv1.conv.weight"])
        self.assertEqual(sum(new.p2_transfer_report["initialized_parameter_counts"].values()),
                         new.p2_transfer_report["initialized_parameters"])

    def test_original_baseline_loading_still_uses_original_path(self):
        old, new = make_model(False), make_model(False)
        new.load(old, verbose=False)
        self.assertFalse(hasattr(new, "p2_transfer_report"))
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(new.state_dict()[key], value), key)

    def test_world_trainer_reconstructs_p2_yaml_and_preserves_four_scale_weights(self):
        class SetupOnly:
            def add_callback(self, *args):
                pass

        NS["DEFAULT_CFG"] = None
        NS["checks"] = types.SimpleNamespace()
        NS["yolo"] = types.SimpleNamespace(detect=types.SimpleNamespace(DetectionTrainer=SetupOnly))
        load("models/yolo/world/train.py", {"WorldTrainer", "on_pretrain_routine_end"})
        trainer = NS["WorldTrainer"].__new__(NS["WorldTrainer"])
        trainer.data = {"nc": 10}
        old = make_model().eval()
        with transfer_imports():
            old.load(make_model(False), verbose=False)
        rebuilt = trainer.get_model(cfg=old.yaml, weights=old, verbose=False)
        self.assertEqual(rebuilt.stride.tolist(), [4, 8, 16, 32])
        self.assertEqual(rebuilt.p2_transfer_report, old.p2_transfer_report)
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(rebuilt.state_dict()[key], value), key)

    def test_training_name_defaults_and_baseline_recipe(self):
        tree = ast.parse((CODE / "train.py").read_text(encoding="utf-8"))
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args"]
        namespace = dict(argparse=argparse)
        exec(compile(ast.Module(body=functions, type_ignores=[]), "train.py", "exec"), namespace)
        with patch.object(sys, "argv", ["train.py"]):
            args = namespace["parse_args"]()
        self.assertEqual((args.name, args.epochs, args.batch, args.imgsz, args.device), ("causal_uav_exp", 75, 8, 1280, "0"))
        with patch.object(sys, "argv", ["train.py", "--name", "hrcd1_p2_detection"]):
            self.assertEqual(namespace["parse_args"]().name, "hrcd1_p2_detection")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

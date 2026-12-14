"""Backbone widths/routing, semantic transfer and training contract regression checks."""
from copy import deepcopy
import ast
from pathlib import Path
import unittest
import torch
import yaml
from gelan_transfer import legacy_origin
from sweep_common import ROOT,recipe
from ultralytics.nn.tasks import parse_model
from ultralytics.nn.modules import RepNCSPELAN4

def config():
    return yaml.safe_load((ROOT/'ultralytics/cfg/models/v8/yolov8x-worldv2-gelan-e-hraf-p2.yaml').read_text())

class GELANTests(unittest.TestCase):
    def test_official_elan_block_state_forward_and_backward_parity(self):
        # Execute only the author's self-contained building blocks, avoiding
        # dependency-heavy detector imports and any full checkpoint on the frontend.
        source=ROOT/'vendor/yolov9/models/common.py'
        tree=ast.parse(source.read_text())
        names={'autopad','Conv','RepConvN','RepNBottleneck','RepNCSP','RepNCSPELAN4'}
        body=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
        namespace=dict(torch=torch,nn=torch.nn)
        exec(compile(ast.Module(body=body,type_ignores=[]),str(source),'exec'),namespace)
        torch.manual_seed(9)
        author=namespace['RepNCSPELAN4'](16,32,16,8,2).eval()
        local=RepNCSPELAN4(16,32,16,8,2).eval()
        local.load_state_dict(author.state_dict(),strict=True)
        x=torch.randn(2,16,8,8,requires_grad=True);z=x.detach().clone().requires_grad_(True)
        a=author(x);b=local(z)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        a.sum().backward();b.sum().backward()
        torch.testing.assert_close(x.grad,z.grad,rtol=0,atol=0)

    def test_native_topology_matches_author_including_second_routing_path(self):
        author=yaml.safe_load((ROOT/'vendor/yolov9/models/detect/yolov9-e.yaml').read_text())['backbone']
        author[0][2]='nn.Identity'
        d=config();self.assertEqual(d['backbone'][:29],author)
        self.assertEqual(d['head'][-1][0],[48,39,42,45])
        self.assertEqual(d['head'][12][0],[39,29])
        self.assertEqual(len(d['backbone'])+len(d['head']),50)

    def test_native_channels_bypass_world_width_multiplier(self):
        d=config();d['backbone']=d['backbone'][:4];d['head']=[]
        model,_=parse_model(d,ch=3,verbose=False)
        self.assertEqual(model[1].conv.out_channels,64)
        self.assertEqual(model[2].conv.out_channels,128)
        self.assertEqual(model[3].cv4.conv.out_channels,256)
        self.assertEqual(model[3].cv1.conv.out_channels,128)
        self.assertEqual(len(model[3].cv2[0].m),2)

    def test_legacy_world_width_is_preserved(self):
        d=config();d.pop('gelan_e_backbone');d['backbone']=[[-1,1,'Conv',[64,3,2]]];d['head']=[]
        model,_=parse_model(d,ch=3,verbose=False)
        self.assertEqual(model[0].conv.out_channels,80)

    def test_semantic_mapping_never_loads_backbone_by_shape(self):
        self.assertIsNone(legacy_origin('model.19.cv1.conv.weight'))
        self.assertIsNone(legacy_origin('model.29.conv.weight'))
        self.assertIsNone(legacy_origin('model.46.detail.conv.weight'))
        self.assertEqual(legacy_origin('model.33.cv1.conv.weight'),'model.9.cv1.conv.weight')
        self.assertEqual(legacy_origin('model.39.attn.ec.weight'),'model.15.attn.ec.weight')

    def test_predictor_slots_retain_physical_p3_p4_p5(self):
        for branch in ['cv2','cv3','cv4']:
            self.assertIsNone(legacy_origin(f'model.49.{branch}.0.0.conv.weight'))
            for target in [1,2,3]:
                self.assertEqual(legacy_origin(f'model.49.{branch}.{target}.0.conv.weight'),
                    f'model.22.{branch}.{target-1}.0.conv.weight')
        self.assertEqual(legacy_origin('model.49.dfl.conv.weight'),'model.22.dfl.conv.weight')

    def test_recipe_only_changes_backbone_initialization_from_matched_control(self):
        r=recipe('A','/tmp/gelan-test')
        self.assertEqual((r['imgsz'],r['epochs'],r['batch'],r['nbs']),(1536,75,8,64))
        self.assertEqual((r['mosaic'],r['mixup'],r['close_mosaic']),(1.,.4,0))
        self.assertEqual((r['optimizer'],r['lr0'],r['seed']),('AdamW',.001,0))
        self.assertEqual(r['pretrained'],'/tmp/gelan-test/initialization/combined.pt')
        self.assertTrue(r['data'].endswith('/VisDrone.yaml'))
        self.assertFalse(r.get('resume',False))

if __name__=='__main__':unittest.main()

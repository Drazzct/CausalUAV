import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from ultralytics.cfg import get_cfg
from sampler_fresh_data import FreshSamplerDataset,crop_labels
from small_object_sampler import balanced_window
from sweep_common import recipe,INITIAL


class FreshSamplerTests(unittest.TestCase):
    def make_dataset(self,root,mosaic=0.,mixup=0.):
        root=Path(root);(root/'images').mkdir();(root/'labels').mkdir()
        for i in range(4):
            cv2.imwrite(str(root/'images'/f'{i}.jpg'),np.full((960,1280,3),100+i,np.uint8))
            (root/'labels'/f'{i}.txt').write_text('3 0.4 0.5 0.01 0.02\n7 0.6 0.5 0.01 0.02\n')
        hyp=get_cfg(overrides=dict(imgsz=1536,mosaic=mosaic,mixup=mixup,degrees=0.,translate=0.,scale=0.,shear=0.,perspective=0.,fliplr=0.,flipud=0.))
        dataset=FreshSamplerDataset(img_path=str(root/'images'),imgsz=1536,batch_size=4,augment=True,hyp=hyp,
            rect=False,cache=False,single_cls=False,stride=32,pad=0.,task='detect',
            data=dict(nc=10,names={i:f'class{i}' for i in range(10)}),fraction=1.)
        dataset._test_hyp=hyp
        return dataset

    def test_crop_is_scaled_before_mosaic_and_keeps_text(self):
        with tempfile.TemporaryDirectory() as root:
            ds=self.make_dataset(root);ds.crop_probability=1.
            with patch('sampler_fresh_data.balanced_window',return_value=((256,96,1024,864),{})):
                item=ds.get_image_and_label(0)
            self.assertEqual(item['ori_shape'],(768,768));self.assertEqual(item['resized_shape'],(1536,1536))
            self.assertEqual(item['img'].shape[:2],(1536,1536));self.assertEqual(len(item['texts']),10)
            self.assertEqual(set(item['cls'].reshape(-1).tolist()),{3.,7.})

    def test_full_branch_is_normal_multimodal_image(self):
        with tempfile.TemporaryDirectory() as root:
            ds=self.make_dataset(root);ds.crop_probability=0.;item=ds.get_image_and_label(0)
            self.assertEqual(max(item['img'].shape[:2]),1536)
            self.assertEqual(item['texts'][3],['class3'])

    def test_mosaic_mixup_preserve_label_text_alignment(self):
        random.seed(13);np.random.seed(13)
        with tempfile.TemporaryDirectory() as root:
            ds=self.make_dataset(root,1.,.4);ds.crop_probability=1.
            for i in range(4):
                item=ds[i]
                self.assertEqual(tuple(item['img'].shape),(3,1536,1536))
                self.assertTrue(np.isfinite(item['bboxes'].numpy()).all())
                for cls in item['cls'].flatten().tolist():
                    self.assertIn(item['texts'][int(cls)],['class3','class7'])
            ds.close_mosaic(ds._test_hyp);item=ds[0]
            self.assertEqual(tuple(item['img'].shape),(3,1536,1536))

    def test_intersecting_boxes_are_clipped_without_discarding_other_classes(self):
        boxes=np.array([[.5,.5,.2,.2],[.75,.5,.4,.2],[.95,.95,.02,.02]],np.float32)
        b,c=crop_labels(boxes,np.array([[3],[7],[0]]),(30,30,70,70),100,100)
        self.assertEqual(c.flatten().tolist(),[3,7]);self.assertTrue(((b>=0)&(b<=1)).all())
        np.testing.assert_allclose(b[0],[.5,.5,.5,.5],atol=1e-6)

    def test_same_sampler_selects_small_and_rare_targets(self):
        boxes=np.array([[.4,.5,.01,.01],[.6,.5,.01,.01],[.5,.5,.2,.2]])
        cls=np.array([[3],[7],[1]]);weights=[1.]*10;weights[7]=3.;counts={3:0,7:0}
        for seed in range(500):
            window,info=balanced_window(boxes,cls,2000,1500,768,weights,random.Random(seed))
            if info['targeted']:
                self.assertIn(info['target_class'],counts);counts[info['target_class']]+=1
        self.assertGreater(counts[7],2*counts[3])

    def test_fresh_recipe_has_full_training_budget_and_original_lr(self):
        r=recipe('A','/tmp/fresh')
        self.assertEqual((r['epochs'],r['batch'],r['imgsz']),(75,8,1536))
        self.assertEqual(r['pretrained'],str(Path('/tmp/fresh/initialization/combined.pt')));self.assertEqual(r['lr0'],.001)
        self.assertFalse(r.get('freeze'));self.assertEqual(r['mosaic'],1.);self.assertEqual(r['mixup'],.4)


if __name__=='__main__':unittest.main()

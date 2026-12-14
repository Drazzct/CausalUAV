import json
from pathlib import Path
import tempfile
import unittest
from select_rerank_on_train import candidates,choose_winner,validate_train_records
from evaluate_train_locked_rerank import load_locked
from region_common import digest


class TrainSelectionTests(unittest.TestCase):
    def test_reject_validation_or_test_from_selection(self):
        for split in ['val','test-dev']:
            with self.assertRaisesRegex(RuntimeError,'rejected'):
                validate_train_records([dict(image=f'/data/VisDrone2019-DET-{split}/images/a.jpg',gt_classes=[0])],1)
        validate_train_records([dict(image='/data/VisDrone2019-DET-train/images/a.jpg',gt_classes=[0])],1)

    def test_reject_duplicate_or_missing_images(self):
        row=dict(image='/data/VisDrone2019-DET-train/images/a.jpg',gt_classes=[0])
        with self.assertRaises(RuntimeError):validate_train_records([row,row],2)
        with self.assertRaises(RuntimeError):validate_train_records([row],2)

    def test_train_ap50_selects_and_fitness_only_breaks_ties(self):
        rows=[dict(name='a',AP50=.8,fitness=.7),dict(name='b',AP50=.81,fitness=.69)]
        self.assertEqual(choose_winner(rows)['name'],'b')
        rows[0]['AP50']=.81;self.assertEqual(choose_winner(rows)['name'],'a')

    def test_candidate_list_is_unique_and_includes_identity(self):
        rows=candidates();keys=[json.dumps(r['recipe'],sort_keys=True) for r in rows]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertTrue(any(not r['recipe']['use_rerank'] and r['recipe']['final_iou']==.5 and r['recipe']['max_det']==300 for r in rows))

    def test_recipe_must_be_train_selected_and_hash_locked(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'locked_recipe.json'
            value=dict(complete=True,selection_split='train',validation_metrics_used_for_selection=False)
            path.write_text(json.dumps(value));path.with_suffix('.sha256').write_text(digest(path)+'\n')
            self.assertEqual(load_locked(path),value)
            path.write_text(json.dumps({**value,'selection_split':'val'}))
            with self.assertRaisesRegex(RuntimeError,'changed'):load_locked(path)
            path.with_suffix('.sha256').write_text(digest(path)+'\n')
            with self.assertRaisesRegex(RuntimeError,'train only'):load_locked(path)


if __name__=='__main__':unittest.main()

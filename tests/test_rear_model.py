"""Synthetic crops only. The optional PyTorch stack is loaded on demand."""
import hashlib
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cheating_racer_detect.errors import AppError
from scripts.road_rear import RearAdvisor, configuration, suggestion


class ReviewGate(unittest.TestCase):
    def test_geometry_score_and_local_config(self):
        pair = [[.2, .5], [.8, .5]]
        self.assertEqual(suggestion(.9, pair), {'centers': pair})
        self.assertEqual(suggestion(.89, pair), {'reason': 'low_score'})
        for points in (pair[::-1], [[.3, .2], [.5, .2]], [[.1, .5], [.9, .2]]):
            self.assertEqual(suggestion(1., points), {'reason': 'geometry'})
        self.assertIsNone(configuration(None))
        for path, digest in [('https://example.invalid/model', '0'*64), (__file__, 'x'*64)]:
            with self.assertRaises(AppError):
                configuration((path, digest))


@unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'requires local PyTorch and NumPy')
class RearExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, torch, rear, train
        import numpy as np
        import torch
        from scripts import rear_model as rear, train_rear as train

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.crops = np.zeros((3, *rear.SHAPE), dtype=np.uint8)
        self.crops[0, 30:36, 8:14, 2] = 255
        self.points = np.full((3, 2, 2), -1, dtype=np.float32)
        self.points[0] = [[.12, .3], [.78, .4]]
        self.labels = np.array([1, 0, 1], dtype=np.uint8)
        self.data = self.crops, self.labels, self.points, {'a'}

    def save(self, **changes):
        arrays = dict(bgr=self.crops, rear=self.labels, points=self.points, group=['a']*3)
        np.savez(self.path/'data.npz', **(arrays | changes))
        return train.dataset(self.path/'data.npz')

    def test_rejects_leakage_partial_pairs_wrong_orientation_and_bad_groups(self):
        self.assertEqual(self.save()[3], {'a'})
        partial = self.points.copy()
        partial[1, 0] = [.3, .4]
        invalid = self.points.copy()
        invalid[0, 1, 1] = np.nan
        for changes in (dict(rear=1-self.labels), dict(points=partial), dict(points=invalid),
                        dict(group=[' ', 'a', 'b']), dict(points=self.points[:, ::-1]),
                        dict(bgr=self.crops[:, :60]), dict(group=np.array([object()]*3))):
            with self.assertRaises(ValueError):
                self.save(**changes)
        self.save()
        p = str(self.path/'data.npz')
        with patch('sys.argv', ['train', p, p, str(self.path/'model')]), patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                train.main()
        self.assertFalse((self.path/'model').exists())

    def test_mirrored_images_predict_opposite_lamp(self):
        batch = rear.inputs(self.crops[[0, 0]], 'cpu')
        points = torch.tensor(self.points[[0, 0]])
        images, target = train.lamp_batch(batch, points, torch.tensor([False, True]))
        torch.testing.assert_close(images[1], batch[0].flip(2))
        torch.testing.assert_close(target, torch.tensor([[.12, .3], [.22, .4]]))

    def test_training_checkpoint_round_trip_and_rejection(self):
        model = train.fit(self.data, 'cpu', steps=2)
        raw = rear.encode(model)
        file = self.path/'weights'
        file.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        loaded = rear.load_model(file, sha)
        for a, b in zip(train.predict(model, self.crops), train.predict(loaded, self.crops)):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            rear.load_model(file, '0'*64)
        for bad in (raw[:-1], raw+b'0', b'x'+raw[1:], raw[:-4]+b'\xff'*4):
            file.write_bytes(bad)
            with self.assertRaises(ValueError):
                rear.load_model(file, hashlib.sha256(bad).hexdigest())

    @unittest.skipUnless(find_spec('cv2'), 'requires OpenCV')
    def test_review_uses_native_visible_cars_and_verified_checkpoint(self):
        raw = rear.encode(rear.RearModel())
        file = self.path/'weights'
        file.write_bytes(raw)
        with self.assertRaises(AppError):
            RearAdvisor((file, '0'*64), 'cpu')
        advisor = RearAdvisor((file, hashlib.sha256(raw).hexdigest()), 'cpu')
        tracks = [dict(detection_bbox=box, identity=[1, cls, i], state=state)
                  for i, (box, cls, state) in enumerate([
                      ([0, 1, 60, 30], 2, 'observed'), ([1, 1, 20, 30], 2, 'observed'),
                      ([10, 2, 60, 31], 2, 'observed'), ([12, 1, 72, 30], 7, 'observed'),
                      ([13, 1, 73, 30], 2, 'predicted')])]
        edge, small, car = advisor.annotate(np.zeros((80, 200, 3), np.uint8), (100, 40), tracks)
        self.assertEqual((edge['reason'], small['reason']), ('edge', 'too_small'))
        self.assertEqual(car['native_box'], [20, 4, 120, 62])
        self.assertEqual(car['identity'], [1, 2, 2])
        self.assertIn('score', car)
        self.assertNotIn('appearance', car)
        self.assertNotIn('peaks', car)

    def test_pair_metric_counts_both_sides_and_reports_pose_separately(self):
        pred = self.points.copy()
        scores = np.array([.3, .9, .7])
        result = train.report(self.data, scores, pred, self.points[0])
        self.assertEqual([result[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 1, 1, 0])
        self.assertEqual((result['pairs'], result['model_hits'], result['joint_hits']), (1, 1, 0))
        pred[0, 1, 1] += .11
        self.assertEqual(train.report(self.data, scores, pred, self.points[0])['model_hits'], 0)

"""Image-side evidence from real pixels, independent of signal semantics."""
from fractions import Fraction
from importlib.util import find_spec
import unittest

from scripts.road_lamps import RearLamps, summarize_lamps
from scripts.road_signals import measure, summarize
from tests.test_tracking import frame


ID = [1, 2, 1]
CAR = dict(identity=ID, state='observed', detection_bbox=[0, 0, 96, 64])


@unittest.skipUnless(find_spec('cv2') and find_spec('numpy'), 'optional road analysis dependencies')
class RearPairTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.image = np.full((64, 96, 3), 96, dtype=np.uint8)
        self.image[24:30, 9:17] = (20, 28, 86)
        self.image[24:30, 77:85] = (20, 28, 86)
        self.lamps = RearLamps()

    def read(self, i, tracks=(CAR,), source=None, image=None):
        pixels = self.image if image is None else image
        amber = measure(pixels, (96, 64), tracks)
        return self.lamps.update(source or frame(i), pixels, tracks, amber)

    def test_waits_for_actual_time_and_scales_coordinates(self):
        image = self.image.repeat(2, 0).repeat(2, 1)
        for i, pts in enumerate((500, 550, 599, 611)):
            pair, = self.read(i, source=frame(i, pts, time_base=Fraction(1, 1000)), image=image)
            if i < 3:
                self.assertEqual(pair['reason'], 'unstable')
        self.assertEqual(pair['left']['pixels'], 192)
        self.assertAlmostEqual(pair['right']['box'][0], 77/96, places=5)
        self.assertFalse(pair['right']['bright'])

    def test_rejects_clipped_unilateral_diffuse_and_competing(self):
        original = self.image.copy()
        self.image[24:30, :17] = (20, 28, 86)
        self.assertEqual(self.read(0)[0]['reason'], 'no_pair')
        self.image[:, :25] = 96
        self.assertEqual(self.read(1)[0]['reason'], 'no_pair')
        self.image[:] = (20, 28, 140)
        self.assertEqual(self.read(2)[0]['reason'], 'diffuse_red')
        self.image[:] = original
        self.image[24:30, 25:33] = (20, 28, 86)
        self.assertEqual(self.read(3)[0]['reason'], 'competing_pairs')

    def test_missing_or_other_vehicle_cannot_supply_a_lamp(self):
        other = dict(CAR, identity=[1, 2, 2], detection_bbox=[60, 10, 96, 40])
        self.assertEqual(self.read(0, (CAR, other))[0]['reason'], 'no_pair')
        self.assertEqual(self.read(1, (dict(CAR, state='prediction_only'),)), [])
        self.assertEqual(self.read(2, (other,))[0]['reason'], 'too_small')
        self.image[:] = 0
        self.assertEqual(self.read(3)[0]['reason'], 'dark')

    def test_gap_clock_origin_and_geometry_restart_stability(self):
        for change in (frame(4), frame(2, 505), frame(2, 503, first_pts=501),
                       frame(2, source_id='other'), frame(2, width=97)):
            self.read(0)
            self.read(1)
            self.assertEqual(self.read(2, source=change)[0]['reason'], 'unstable')
        self.read(0)
        self.read(1)
        self.assertEqual(self.read(2, (dict(CAR, identity=[1, 2, 9]),))[0]['reason'], 'unstable')

    def test_failed_measurement_light_change_and_drift_break_history(self):
        self.read(0)
        self.read(1)
        with self.assertRaises(ValueError):
            self.lamps.update(frame(2), self.image, [CAR], [dict(identity=[1, 2, 9])])
        self.assertEqual(self.read(2)[0]['reason'], 'unstable')
        self.read(3)
        self.lamps.update(frame(4), self.image, [CAR], [dict(identity=ID, reason='light_change')])
        self.read(5)
        self.assertEqual(self.read(6)[0]['reason'], 'unstable')
        self.image[24:30, 9:17] = 96
        self.image[24:30, 21:29] = (20, 28, 86)
        self.assertEqual(self.read(7)[0]['reason'], 'unstable')

    def clip(self, amber=(), red=(), lost=(), single=False):
        rows = []
        for i in range(18):
            image = self.image.copy()
            if i in red:
                image[24:30, 9:17] = (20, 35, 240)
                if not single:
                    image[24:30, 77:85] = (20, 35, 240)
                image[12:15, 40:56] = (20, 35, 230)
            if i in amber:
                image[31:34, 11:15] = (15, 160, 232)
            tracks = [] if i in lost else [CAR]
            sample = measure(image, (96, 64), tracks)
            lamps = self.lamps.update(frame(i), image, tracks, sample)
            rows.append(dict(ordinal=i, review_time=str(frame(i).time), rear_lamps=lamps, amber=sample))
        hints = [dict(identity=ID, source_ordinal=i, signal='unknown') for i in (3, 4, 12)]
        indicators = summarize(rows, hints)
        item, = summarize_lamps(rows, indicators, hints)
        return item, hints, indicators[0]

    def test_bilateral_group_does_not_leak_future_or_bridge_missing_samples(self):
        item, hints, indicator = self.clip(red=range(3, 13), lost=[6])
        self.assertFalse(hints[0]['rear_lamps']['bilateral_red'])
        self.assertEqual(hints[1]['rear_lamps']['bilateral_red'],
                         [dict(first='3/10', last='2/5', upper_frames=2)])
        self.assertEqual(item['bilateral_red'], [dict(first='3/10', last='1/2', upper_frames=3),
                                                 dict(first='9/10', last='6/5', upper_frames=4)])
        self.assertEqual(indicator['state'], 'unknown')
        self.assertTrue(all(h['signal'] == 'unknown' for h in hints))

    def test_single_red_and_transients_are_not_paired_activation(self):
        for events, single in (([3, 5, 7], False), (range(4, 14), True)):
            self.assertFalse(self.clip(red=events, single=single)[0]['bilateral_red'])

    def test_pulses_must_have_two_measured_neighbors(self):
        item, hints, indicator = self.clip(amber=[3, 4, 10, 11])
        self.assertEqual(indicator['state'], 'left_blink_candidate')
        self.assertEqual(item['amber_links']['left'], ['same', 'same'])
        self.assertEqual(hints[1]['rear_lamps']['amber_links']['left'], [])
        self.assertEqual(hints[2]['rear_lamps']['amber_links']['left'], ['same', 'same'])
        self.assertFalse(item['bilateral_red'])
        self.image[:, 70:] = 96
        self.assertEqual(self.clip(amber=[3, 4, 10, 11])[0]['amber_links']['left'], ['unknown']*2)

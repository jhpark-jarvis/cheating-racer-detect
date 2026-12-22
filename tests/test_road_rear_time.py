"""Synthetic observations with irregular PTS and adversarial track discontinuities."""
from dataclasses import replace
from fractions import Fraction
import unittest

from cheating_racer_detect.tracking import Frame
from scripts.road_rear_time import RearHistory


def tick(index, ms=None):
    return Frame('road', 0, index, 730+(index*100 if ms is None else ms), Fraction(1, 1000), 730, 640, 480)


def item(score=.95, key=(1, 2, 7), box=(100, 100, 300, 200), x=.20):
    return {'identity': list(key), 'native_box': list(box), 'score': score,
            'appearance': bytes([50, 90]*144),
            'peaks': [[x, .45], [.8, .45]]}


def update(state, frame, records, extra=(), size=(640, 480)):
    boxes = [(r['identity'], r['native_box']) for r in records]
    return state.update(frame, records, boxes+list(extra), size)


def primed():
    state = RearHistory()
    for i in range(2):
        update(state, tick(i), [item()])
    return state


class RearTimeline(unittest.TestCase):
    def test_causal_support_and_local_filter_on_variable_pts(self):
        history = RearHistory()
        first, = update(history, tick(0), [item(.9)])
        weak, = update(history, tick(1, 40), [item(.9)])
        early, = update(history, tick(2, 85), [item(.89)])
        self.assertEqual(early, {'state': 'unknown', 'reason': 'insufficient_support'})
        update(history, tick(3, 100), [item()])
        measured = item(.2, x=.30)
        recovered, = update(history, tick(4, 176), [measured])
        self.assertEqual((first['state'], weak['state'], recovered['state']), ('direct', 'direct', 'supported'))
        self.assertEqual((recovered['first_anchor_pts'], recovered['last_anchor_pts']), (730, 830))
        self.assertEqual((recovered['samples'], recovered['anchors']), (5, 3))
        self.assertAlmostEqual(recovered['centers'][0][0], .25)
        self.assertEqual(measured['peaks'][0][0], .30)
        self.assertEqual(first['centers'], item()['peaks'])

    def test_supported_predictions_never_extend_the_four_second_window(self):
        history = primed()
        for i in range(2, 41):
            result, = update(history, tick(i), [item(.8)])
            self.assertEqual(result['state'], 'supported')
            self.assertEqual(result['last_anchor_pts'], 830)
        expired, = update(history, tick(41, 4001), [item(.8)])
        self.assertEqual(expired['state'], 'unknown')

    def test_source_and_clock_breaks_discard_history(self):
        for frame in (tick(3), tick(2, 251), tick(2, 100), tick(2, 99),
                      replace(tick(2), source_id='other'), replace(tick(2), stream_index=1),
                      replace(tick(2), first_pts=729), replace(tick(2), width=800),
                      replace(tick(2), time_base=Fraction(1, 1001))):
            with self.subTest(frame=frame):
                value, = update(primed(), frame, [item(.89)])
                self.assertEqual(value['state'], 'unknown')
        value, = update(primed(), tick(2), [item(.7)], size=(1280, 960))
        self.assertEqual(value['state'], 'unknown')

    def test_id_disappearance_jumps_occlusion_and_bad_geometry_reset_evidence(self):
        for records, extra in (
            ([], []), ([item(key=(2, 2, 7))], []), ([item(key=(1, 2, 9))], []),
            ([item(.8, box=(240, 100, 440, 200))], []),
            ([item(.8, box=(100, 100, 370, 200))], []),
            ([item(.8, x=.34)], []), ([item(.19)], []), ([item(x=.7)], []),
            ([item()], [([1, 7, 3], (125, 110, 150, 150))]),
            ([dict(identity=[1, 2, 7], native_box=[0, 0, 10, 10], reason='edge')], [])):
            with self.subTest(records=records):
                history = primed()
                for pred in update(history, tick(2), records, extra):
                    self.assertNotEqual(pred['state'], 'supported')
                after, = update(history, tick(3), [item(.7)])
                self.assertEqual(after['state'], 'unknown')

    def test_no_drift_through_intermediate_samples(self):
        history = primed()
        update(history, tick(2), [item(.7, x=.29)])
        result, = update(history, tick(3), [item(.7, x=.37)])
        self.assertEqual(result['state'], 'unknown')

    def test_same_box_and_centers_do_not_bridge_a_different_car(self):
        for pixels in ([90, 50], [110, 150], [70, 70]):
            history = primed()
            swapped = dict(item(.8), appearance=bytes(pixels*144))
            after, = update(history, tick(2), [swapped])
            self.assertEqual(after['state'], 'unknown')
            restored, = update(history, tick(3), [item(.8)])
            self.assertEqual(restored['state'], 'unknown')

    def test_slow_color_change_is_checked_against_original_anchors(self):
        history = primed()
        for i, levels in enumerate(([70, 110], [90, 130]), 2):
            value, = update(history, tick(i), [dict(item(.7), appearance=bytes(levels*144))])
            self.assertEqual(value['state'], 'supported' if i == 2 else 'unknown')

    def test_distinct_tracks_and_duplicate_rejection(self):
        history = primed()
        other = item(.7, key=(1, 2, 8), box=(320, 100, 520, 200))
        a, b = update(history, tick(2), [other, item(.7)])
        self.assertEqual((a['state'], b['state']), ('unknown', 'supported'))
        with self.assertRaises(ValueError):
            update(history, tick(3), [item(), item()])
        after, = update(history, tick(3), [item(.7)])
        self.assertEqual(after['state'], 'unknown')

    def test_occluded_smoothed_location_does_not_leak(self):
        result, = update(primed(), tick(2), [item(.8, x=.30)], [([1, 2, 9], (148, 140, 152, 150))])
        self.assertEqual(result, {'state': 'unknown', 'reason': 'unstable'})

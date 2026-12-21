"""Native amber components and exact, bounded review-clock evidence."""
from fractions import Fraction
from importlib.util import find_spec
import unittest

from scripts.road_signals import measure, summarize


ID = [1, 2, 1]
BLINK = (2, 3, 9, 10)


def sequence(left=BLINK, right=(), gap=None, step=Fraction(1, 10)):
    rows = []
    for i in range(25):
        sample = {'identity': ID}
        for side, active, x in [('left', left, .22), ('right', right, .8)]:
            if i in active:
                sample[side] = {'center': [x, .35], 'pixels': 5}
        rows.append({'ordinal': i+40, 'review_time': str(step*i),
                     'amber': [sample] if i != gap else []})
    return rows


class Repetition(unittest.TestCase):
    def test_hint_has_no_future_and_expires_independently_of_clip(self):
        hints = [{'source_ordinal': i+40, 'identity': ID, 'signal': 'unknown'}
                 for i in (10, 11, 22)]
        item, = summarize(sequence(), hints)
        self.assertEqual(item['state'], 'left_blink_candidate')
        self.assertEqual(item['pulses']['left'], [['1/5', '2/5'], ['9/10', '11/10']])
        self.assertEqual([h['indicator']['state'] for h in hints],
                         ['unknown', 'left_blink_candidate', 'unknown'])
        self.assertTrue(all(h['signal'] == 'unknown' for h in hints))

    def test_vfr_and_real_period(self):
        rows = sequence(left=(), right=BLINK)
        rows[2]['review_time'] = '21/100'
        self.assertEqual(summarize(rows, [])[0]['pulses']['right'][0][0], '21/100')
        for step in [Fraction(1, 20), Fraction(1, 5)]:
            self.assertEqual(summarize(sequence(step=step), [])[0]['state'], 'unknown')

    def test_does_not_join_gaps_or_recycled_ids(self):
        for kind in ['missing', 'ordinal', 'time', 'dark', 'id', 'drift', 'noise']:
            rows = sequence(gap=6 if kind == 'missing' else None)
            sample = rows[6]['amber']
            if kind == 'ordinal':
                rows[6]['ordinal'] += 1
            if kind == 'time':
                rows[6]['review_time'] = '69/100'
            if kind == 'dark':
                sample[0]['reason'] = 'dark'
            if kind == 'id':
                sample[0]['identity'] = [2, 2, 1]
            if kind == 'drift':
                for i in [9, 10]:
                    rows[i]['amber'][0]['left']['center'][0] = .45
            if kind == 'noise':
                sample[0]['left'] = {'center': [.2, .4]}
            with self.subTest(kind=kind):
                self.assertTrue(all(t['state'] == 'unknown' for t in summarize(rows, [])))

    def test_incomplete_transient_and_steady_do_not_vote_off(self):
        for active in [(), (2,), (1, 2), (0, 1, 7, 8), (16, 17, 23, 24),
                       (2, 3, 5, 6), (2, 3, 18, 19), range(1, 23)]:
            with self.subTest(active=active):
                self.assertEqual(summarize(sequence(active), [])[0]['state'], 'unknown')

    def test_synchronous_and_conflicting_patterns(self):
        self.assertEqual(summarize(sequence(right=BLINK), [])[0]['state'], 'both_blink_candidate')
        item, = summarize(sequence(right=(5, 6, 12, 13)), [])
        self.assertEqual((item['state'], item['reason']), ('unknown', 'mixed_sides'))


@unittest.skipUnless(find_spec('cv2') and find_spec('numpy'), 'optional road analysis dependencies')
class Patches(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.image = np.full((120, 240, 3), 100, dtype='uint8')
        self.track = {'identity': ID, 'state': 'observed', 'detection_bbox': [10, 10, 110, 50]}

    def read(self, *others):
        return measure(self.image, (120, 60), [self.track, *others])[0]

    def test_only_native_localized_amber(self):
        self.image[55:57, 160:162] = (20, 175, 250)
        self.image[55:60, 60:66] = (25, 40, 255)  # red brake
        self.image[56, 110] = (0, 140, 255)
        self.image[25:28, 55:59] = (20, 175, 250)  # above search band
        self.assertEqual(self.read(), {'identity': ID, 'level': 100,
                                       'right': {'pixels': 4, 'center': [.705, .45]}})
        self.assertEqual(measure(self.image, (120, 60), [dict(self.track, state='prediction_only')]), [])

    def test_competition_overlap_small_and_unusable_exposure(self):
        self.image[54:57, 60:65] = (0, 160, 255)
        self.assertEqual(self.read(dict(self.track, identity=[1, 2, 2]))['reason'], 'overlap')
        self.image[54:57, 80:85] = (0, 160, 255)
        self.assertEqual(self.read()['reason'], 'competing')
        self.image[:] = 0
        self.assertEqual(self.read()['reason'], 'dark')
        self.image[:] = (0, 160, 255)
        self.assertEqual(self.read()['reason'], 'diffuse')
        self.track['detection_bbox'] = [10, 10, 30, 50]
        self.assertEqual(self.read()['reason'], 'too_small')

    def test_global_light_shift_with_repeating_amber_is_rejected(self):
        rows = sequence()
        for i, row in enumerate(rows):
            self.image[:] = 155 if i in BLINK else 100
            if i in BLINK:
                self.image[54:58, 58:62] = (0, 160, 255)
            row['amber'] = measure(self.image, (120, 60), [self.track], rows[i-1]['amber'] if i else ())
        item, = summarize(rows, [])
        self.assertEqual((item['state'], item['excluded']), ('unknown', {'light_change': 4}))

"""Geometric hints, time limits, failures and actual MP4 transport. No external weights."""
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cheating_racer_detect.analysis import DetectorBatch, DetectorObservation, LaneBatch, LaneSlot, Letterbox
from cheating_racer_detect.errors import AppError
from cheating_racer_detect.media import Frame as Tick, Timeline
from cheating_racer_detect.tools import discover_tools
from cheating_racer_detect.tracking import Box
from scripts import road_review as road
from scripts.road_cues import CrossingHints, section_x, road_tracker
from tests import fixtures
from tests.test_tracking import frame, detection


def lanes(source, gap=False):
    points = tuple((48., float(i)*.8) if i != 49 or not gap else None for i in range(72))
    slots = (LaneSlot(1, 'row', tuple(p is not None for p in points), points),
             LaneSlot(2, 'row', (False,)*72, (None,)*72),
             LaneSlot(0, 'column', (False,)*81, (None,)*81),
             LaneSlot(3, 'column', (False,)*81, (None,)*81))
    return LaneBatch(source, 'lane', 0, slots)


class Hints(unittest.TestCase):
    def test_section_uses_only_adjacent_anchors(self):
        self.assertEqual(section_x([(1, 0), (3, 2)], 1), 2.)
        self.assertIsNone(section_x([(1, 0), None, (3, 2)], 1))
        self.assertIsNone(section_x([(1, 0), (3, 2)], 3))

    def sequence(self, failure=None):
        stream = CrossingHints()
        result = []
        for i, cx in enumerate([41, 41, 41, 47, 53, 53, 53, 53]):
            source = frame(i if failure != 'skip' or i < 3 else i+1)
            if failure == 'clock' and i >= 3:
                source = frame(i, 510+i)
            track = {'identity': [1, 2, 2 if failure == 'new' and i >= 3 else 1],
                     'state': 'prediction_only' if failure == 'lost' and i == 3 else 'observed',
                     'detection_bbox': [cx-12, 20, cx+12, 39.5]}
            result.extend(stream.update(source, [track], lanes(source, failure == 'gap' and i == 3)))
        return result

    def test_stable_crossing_is_a_single_unknown_signal_hint(self):
        event, = self.sequence()
        self.assertEqual((event['direction'], event['source_ordinal'], event['signal']), ('right', 6, 'unknown'))

    def test_missing_observation_or_clock_break_does_not_bridge(self):
        for key in ('new', 'lost', 'gap', 'skip', 'clock'):
            with self.subTest(key=key):
                self.assertFalse(self.sequence(key))
        with self.assertRaises(ValueError):
            CrossingHints().update(frame(), [], lanes(frame(1)))

    def jump(self, offsets, *, gap=None, lost=None, dt=1, shifted=None):
        from dataclasses import replace
        stream = CrossingHints()
        result = []
        for i, x in enumerate(offsets):
            source = frame(i, 500+i*dt)
            batch = lanes(source, gap=i == gap)
            first, *rest = batch.slots
            points = tuple(None if p is None else (48.-x, p[1]) for p in first.points)
            batch = replace(batch, slots=(replace(first, points=points), *rest))
            center = 48 if shifted != i else 39
            track = {'identity': [1, 2, 1], 'state': 'observed',
                     'detection_bbox': [center-12, 20, center+12, 39.5]}
            result.extend(stream.update(source, [] if i == lost else [track], batch))
        return result

    def test_one_isolated_lane_jump_requires_fresh_opposite_side(self):
        offsets = [-6]*3 + [0, -15, 1] + [6]*3
        hint, = self.jump(offsets)
        self.assertEqual((hint['direction'], hint['rejected_ordinal'], hint['source_ordinal'],
                          hint['signal']), ('right', 4, 8, 'unknown'))
        self.assertEqual(self.jump([-n for n in offsets])[0]['direction'], 'left')
        self.assertFalse(self.jump(offsets[:-1]))
        for args in (dict(lost=4),dict(gap=4),dict(gap=5),dict(dt=2),dict(shifted=4)):
            with self.subTest(args=args):
                self.assertFalse(self.jump(offsets, **args))

    def test_jump_does_not_restore_large_drift_repeated_jump_or_late_return(self):
        for middle in ([0,-15,-14,1], [0,-15,6], [0,-15,1,-15,1], [0,-15]+[0]*9,
                       [-6,-21,-6], [0,-15,1,-6,-6,-6]):
            with self.subTest(middle=middle):
                hints = self.jump([-6]*3 + middle + [6]*3)
                self.assertFalse(any('rejected_ordinal' in hint for hint in hints))

    def test_bounded_span_uses_real_pts_with_offset(self):
        clock = Timeline(Fraction(1, 30), tuple(Tick(i+50, 1) for i in range(150)))
        start, end, ticks, first = road.span(clock, '0.1', None)
        self.assertEqual((str(start), first, len(ticks), ticks[-1].pts), ('0.1', 3, 120, 172))
        for bad in ('1e99999999', 'NaN', '-1', '9', '0.1'):
            with self.assertRaises(AppError):
                road.span(clock, '0.1', bad)
        with self.assertRaises(AppError):
            road.span(clock, '0', '5')

    def test_resize_and_bounds(self):
        self.assertEqual(road.resolution(1920, 1080), (960, 540))
        self.assertEqual(road.resolution(1242, 376), (960, 290))
        for pair in ((1920,1082),(2048,800),(8,600)):
            with self.assertRaises(AppError):
                road.resolution(*pair)

    def test_exception_cancellation_and_source_change_never_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.mp4'
            out = Path(folder)/'run'
            path.write_bytes(b'owned')
            for failure in (KeyboardInterrupt(), RuntimeError(), OSError()):
                with patch.object(road, 'build', side_effect=failure), self.assertRaises(type(failure)):
                    road.analyze(path,out,None,tools=True)
                self.assertEqual(list(Path(folder).iterdir()), [path])

            def changed(source, stage, *args):
                for name in ('render.bgr', 'pixels.bgr'):
                    (stage/name).touch()
                source.write_bytes(b'changed')
                return {}
            with patch.object(road, 'build', side_effect=changed), self.assertRaises(AppError) as error:
                road.analyze(path,out,None,tools=True)
            self.assertEqual(error.exception.code, 'INPUT_CHANGED')
            self.assertFalse(out.exists())


class Scripted:
    model_id = 'detector'
    lane_id = 'lane'
    device = 'fixture'

    def detect(self, source, image):
        assert not image.flags.writeable
        return DetectorBatch(source, (DetectorObservation(0, 2, Box(31,16,61,40), .9, self.model_id),),
                             Letterbox(source.width,source.height),self.model_id)

    def boundaries(self, source, pixels):
        return lanes(source)


try:
    TOOLS = discover_tools()
except AppError:
    TOOLS = None


@unittest.skipUnless(TOOLS and find_spec('cv2') and find_spec('numpy'), 'requires local FFmpeg and tracking')
class Native(unittest.TestCase):
    def test_native_patches_on_trimmed_resized_video_and_cleanup(self):
        import numpy as np

        class Car(Scripted):
            lane_id = None

            def detect(self, source, image):
                box = Box(60, 12, 180, 84)
                return DetectorBatch(source, (DetectorObservation(0, 2, box, .95, self.model_id),),
                                     Letterbox(source.width, source.height), self.model_id)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, out = root/'test.mp4', root/'run'
            images = np.full((18, 144, 1440, 3), 96, dtype='uint8')
            images[[4, 5, 11, 12], 54:58, 122:126] = (0, 160, 248)
            for x in (116, 232):
                images[:, 62:70, x:x+16] = (24, 32, 108)
                images[14:17, 62:70, x:x+16] = (24, 32, 230)
            fixtures.run([TOOLS.ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                          '-s', '1440x144', '-r', '10', '-i', '-', '-c:v', 'libx264', '-crf', '10',
                          '-pix_fmt', 'yuv420p', path], data=images.tobytes())
            before = fixtures.sha256(path)
            with self.assertRaises(KeyboardInterrupt):
                with patch.object(road, 'measure', side_effect=KeyboardInterrupt):
                    road.analyze(path, out, Car(), start='0.2')
            self.assertEqual(list(root.iterdir()), [path])
            data = road.analyze(path, out, Car(), start='0.2')
            self.assertEqual(data['analysis_size'], [960, 96])
            self.assertEqual(data['counts']['blinking_tracks'], 1)
            self.assertEqual(data['counts']['rear_pair_tracks'], 1)
            self.assertEqual(data['counts']['bilateral_red_tracks'], 1)
            pair, = data['rear_lamps']
            self.assertEqual(pair['amber_links']['left'], ['same', 'same'])
            self.assertEqual(pair['bilateral_red'], [dict(first='6/5', last='7/5', upper_frames=0)])
            self.assertEqual(data['signal'], 'unknown')
            self.assertEqual(data['indicators'][0]['pulses']['left'], [['1/5', '2/5'], ['9/10', '11/10']])
            observed = [r for r in data['frames'] if 'left' in r['amber'][0]]
            self.assertEqual([r['ordinal'] for r in observed], [4, 5, 11, 12])
            self.assertEqual(observed[0]['amber'][0]['left']['pixels'], 16)
            self.assertEqual(fixtures.sha256(path), before)
            self.assertFalse(list(out.rglob('*.bgr')))
            self.assertNotIn('rear_predictor', data)
            self.assertNotIn('rear_predictions', data['frames'][0])

            class Advisor:
                info = {'method': 'fixture'}

                def annotate(self, image, size, tracks, *, frame, history):
                    assert image.shape == (144, 1440, 3) and size == (960, 96)
                    assert size == (frame.width, frame.height) and isinstance(history, road.RearHistory)
                    return [{'identity': t['identity'], 'centers': [[.25, .5], [.75, .5]],
                             'temporal': {'state': 'unknown', 'reason': 'overlap'}} for t in tracks]

            extra = road.analyze(path, root/'extra', Car(), start='0.2', advisor=Advisor())
            self.assertEqual(extra.pop('rear_predictor'), Advisor.info)
            self.assertEqual(extra.pop('rear_history')['method'], 'rear-history-v1')
            self.assertEqual(extra['counts'].pop('temporal_pairs'), 0)
            self.assertEqual(extra['counts'].pop('history_supported'), 0)
            self.assertEqual(extra['counts'].pop('predicted_pairs'), 16)
            for row in extra['frames']:
                pred, = row.pop('rear_predictions')
                self.assertEqual(pred['identity'], row['observed'][0]['identity'])
            for result in (data, extra):
                result.pop('seconds')
            self.assertEqual(extra, data)

    def test_tracking_only_skips_lanes_and_preserves_observed_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pixels = root/'pixels.bgr'
            frames = [frame(0), frame(1)]
            pixels.write_bytes(bytes(96*64*3*len(frames)))
            detector = Scripted()
            detector.lane_id = None
            with patch.object(detector, 'boundaries', side_effect=AssertionError):
                rows, hints, times = road.analyze_pixels(
                    detector, frames, pixels, root/'output', lambda *_: None, 'strict')
            self.assertEqual(times['lanes'], 0)
            self.assertEqual(hints, [])
            self.assertEqual([row['slots'] for row in rows], [[], []])
            self.assertEqual([row['source_pts'] for row in rows], [500, 501])
            self.assertEqual([row['observed'][0]['identity'] for row in rows], [[1,2,1]]*2)

    def pair(self, mode, now=(10, 20), gap=False):
        tracker = road_tracker(mode)
        start = frame()
        tracker.update(start, [detection(start, i, x=x) for i, x in enumerate((10, 20))])
        if gap:
            tracker.update(frame(1), [])
            tracker.update(frame(2), [])
        next_frame = frame(3 if gap else 1)
        return tracker.update(next_frame, [detection(next_frame, i, x=x) for i, x in enumerate(now)])

    def test_mutual_winners_only_in_experimental_mode(self):
        self.assertTrue(self.pair('strict')['ambiguities'])
        report = self.pair('mutual', (20,10))
        self.assertFalse(report['ambiguities'])
        self.assertEqual([(t['identity'][2],t['detection_index']) for t in report['tracks']], [(1,1),(2,0)])

    def test_mutual_ambiguity_duplicate_unbalanced_and_expired(self):
        for centers in ((14,16),(10,10),(10,), (10,13,20)):
            with self.subTest(centers=centers):
                report = self.pair('mutual',centers)
                self.assertTrue(report['ambiguities'])
                self.assertFalse(report['tracks'])
        self.assertTrue(self.pair('mutual',gap=True)['ambiguities'])

    def crowded(self, mode='guarded', winner=.9, extra=.4, x=10, y=42, age=1, width=64):
        from dataclasses import replace

        def car(current, idx, left, score):
            return replace(detection(current, idx, score=score), box=Box(left, 10, left+width, 50))

        tracker = road_tracker(mode)
        start = frame(width=160)
        tracker.update(start, [car(start, 0, 10, .9)])
        for i in range(1, age):
            tracker.update(frame(i, width=160), [])
        now = frame(age, width=160)
        return tracker.update(now, [car(now, 2, y, extra), car(now, 1, x, winner)])

    def test_guarded_requires_strong_winner_keeps_both_detections(self):
        for mode in ('strict', 'mutual'):
            self.assertTrue(self.crowded(mode)['ambiguities'])
        report = self.crowded(winner=.7, extra=.69)
        self.assertFalse(report['ambiguities'])
        self.assertEqual(len(report['detections']), 2)
        self.assertEqual([(t['identity'], t['detection_index']) for t in report['tracks']],
                         [([1, 2, 1], 1)])

    def test_guarded_rejects_small_stale_duplicate_or_competing_assignments(self):
        for case in (dict(extra=.7), dict(winner=.69), dict(x=22), dict(y=16),
                     dict(age=3), dict(y=10), dict(width=63), dict(x=21, y=10)):
            with self.subTest(**case):
                report = self.crowded(**case)
                self.assertTrue(report['ambiguities'])
                self.assertFalse(report['tracks'])
        for centers in ((10,), (10, 20, 23), (14, 16), (20,10)):
            self.assertTrue(self.pair('guarded', centers)['ambiguities'])

    def test_cancel_during_iteration_invalidates_history(self):
        tracker = road_tracker('mutual')
        tracker.update(frame(),[detection(frame())])
        def abort():
            yield detection(frame(1))
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            tracker.update(frame(1),abort())
        self.assertEqual(tracker.update(frame(2),[])['reset_reason'],'failed_update')

    def test_selected_vfr_interval_and_output_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = fixtures.generate(TOOLS,root/'fixtures')
            source, out = paths['vfr'],root/'out'
            before = fixtures.sha256(source)
            with self.assertRaises(AppError):
                road.analyze(paths['rotation90'],out,Scripted())
            result = road.analyze(source,out,Scripted(),start='0.05',end='1.01')
            self.assertEqual([row['ordinal'] for row in result['frames']], [1,2,3,4,5])
            self.assertEqual(fixtures.timestamps(TOOLS,out/'review.mp4'), [0.,.2,.5,.6,.9])
            self.assertEqual(result['counts']['observed'], 5)
            self.assertEqual(result['counts']['tracks'], 1)
            self.assertEqual(result['signal'], 'unknown')
            self.assertEqual(result['association'], 'strict')
            self.assertTrue((out/'original/clip.mp4').is_file())
            self.assertFalse(list(out.glob('*.bgr')))
            with self.assertRaises(AppError):
                road.analyze(source,out,Scripted())
            self.assertEqual(fixtures.sha256(source),before)

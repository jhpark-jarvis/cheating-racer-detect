"""Continuous observation, bounded frame storage and verified merged clips."""
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cheating_racer_detect.errors import AppError
from scripts import road_scan as road
from tests import fixtures
from tests.test_road_review import Scripted, TOOLS, lanes


class MovingBoundary(Scripted):
    def boundaries(self, source, pixels):
        batch = lanes(source)
        first, *rest = batch.slots
        x = 39. if 120 <= source.ordinal < 130 else 53.
        slot = replace(first, points=tuple((x, y) for _, y in first.points))
        return replace(batch, slots=(slot, *rest))


class Windows(unittest.TestCase):
    def test_unordered_hints_merge_touching_ranges_keep_indices_and_clip_edges(self):
        hints = [{'source_time': t} for t in ('19', '7', '1', '33/2')]
        self.assertEqual(road.windows(hints, Fraction(20)),
                         [[0, 9, [2, 1]], [Fraction(25, 2), 20, [3, 0]]])
        self.assertEqual(road.windows([], Fraction(20)), [])


@unittest.skipUnless(TOOLS and find_spec('cv2') and find_spec('numpy'), 'requires local FFmpeg and tracking')
class Scan(unittest.TestCase):
    def make(self, root):
        path = root/'drive.mp4'
        fixtures.run([TOOLS.ffmpeg, '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                      'color=gray:s=96x64:r=10:d=16', '-c:v', 'libx264', '-bf', '0', path])
        return path

    def test_continuous_ids_and_crossings_on_either_side_of_120(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, out = self.make(root), root/'out'
            before = fixtures.sha256(path)
            data = road.scan(path, out, MovingBoundary(), tools=TOOLS)
            self.assertEqual((data['frames'], data['signal']), (160, 'unknown'))
            self.assertEqual([h['source_ordinal'] for h in data['hints']], [122, 132])
            self.assertEqual([h['identity'] for h in data['hints']], [[1, 2, 1]]*2)
            self.assertEqual([h['direction'] for h in data['hints']], ['right', 'left'])
            self.assertTrue(all(h['indicator']['state'] == 'unknown' for h in data['hints']))
            self.assertTrue(all(h['rear_lamps']['pair_frames'] == 0 for h in data['hints']))
            group, = data['clips']
            self.assertEqual(group['hint_indices'], [0, 1])
            self.assertEqual(Fraction(group['origin']), Fraction('8.2'))
            self.assertEqual([h['window_frames'] for h in data['hints']], [41, 41])
            self.assertEqual([h['positions'][-1][0] for h in data['hints']], ['61/5', '66/5'])
            self.assertTrue(all(len(h['positions']) == 41 for h in data['hints']))
            self.assertEqual((Fraction(group['first']), Fraction(group['end'])),
                             (Fraction('8.2'), Fraction('15.2')))
            self.assertEqual(len(fixtures.timestamps(TOOLS, out/group['path'])), 70)
            self.assertEqual(json.loads((out/'scan.json').read_text()), data)
            self.assertIn('crossing-0001/clip.mp4', (out/'index.html').read_text(encoding='utf8'))
            self.assertEqual(fixtures.sha256(path), before)
            self.assertFalse(list(out.rglob('*.bgr')))
            with self.assertRaises(AppError):
                road.scan(path, out, MovingBoundary(), tools=TOOLS)

    def test_cancel_and_failed_export_leave_no_partial_then_no_candidate_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, out = self.make(root), root/'out'

            def stop(i, _):
                if i == 121:
                    raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                road.scan(path, out, MovingBoundary(), tools=TOOLS, progress=stop)
            with patch.object(road, 'create_clip', side_effect=OSError), self.assertRaises(OSError):
                road.scan(path, out, MovingBoundary(), tools=TOOLS)
            self.assertEqual(list(root.iterdir()), [path])
            data = road.scan(path, out, Scripted(), tools=TOOLS)
            self.assertEqual(data['clips'], [])
            self.assertEqual(set(out.iterdir()), {out/'scan.json', out/'index.html'})

    def test_original_change_before_publication_discards_clips_and_html(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, out = self.make(root), root/'out'
            render = road._index

            def changed(stage, report):
                render(stage, report)
                path.write_bytes(b'changed')

            with patch.object(road, '_index', side_effect=changed), self.assertRaises(AppError) as caught:
                road.scan(path, out, MovingBoundary(), tools=TOOLS)
            self.assertEqual(caught.exception.code, 'INPUT_CHANGED')
            self.assertEqual(list(root.iterdir()), [path])

    def test_scaled_and_native_views_match_separate_vfr_decodes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'vfr.mp4'
            fixtures.run([TOOLS.ffmpeg, '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                          'testsrc2=s=1024x128:r=10:d=2', '-vf', "select='not(eq(mod(n,3),1))',setpts=PTS+2/TB",
                          '-fps_mode', 'passthrough', '-c:v', 'libx264', '-bf', '0', path])
            times = fixtures.timestamps(TOOLS, path)
            self.assertEqual(times[:3], [2., 2.2, 2.3])
            records = []
            road._stream(path, TOOLS, (1024,128), (960,120), len(times),
                         lambda _, pixels, full: records.append((pixels, full.tobytes())))
            for index, vf in enumerate(('scale=960:120:flags=area','null')):
                expected = fixtures.run([TOOLS.ffmpeg, '-v', 'error', '-i', path, '-vf', vf,
                                         '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'])
                self.assertTrue(expected == b''.join(row[index] for row in records))
            for count in [len(times)-1, len(times)+1]:
                with self.assertRaises(AppError):
                    road._stream(path, TOOLS, (1024,128), (960,120), count, lambda *_: None)

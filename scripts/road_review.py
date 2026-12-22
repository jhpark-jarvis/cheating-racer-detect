"""Bounded local road review. Run from the source checkout via python -m scripts.road_review."""
import argparse
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from time import perf_counter

from cheating_racer_detect.analysis import DetectorTrackerBridge
from cheating_racer_detect.errors import AppError
from cheating_racer_detect.media import _input_options, _rotation, select_frames, validate_container
from cheating_racer_detect.paths import destination_path, local_path, source_path
from cheating_racer_detect.review.overlay import pixel_edges
from cheating_racer_detect.review.video import encode_preview, interval
from cheating_racer_detect.service import _identity, _publish, _sha256, create_clip
from cheating_racer_detect.source import inspect_source, source_session
from cheating_racer_detect.tools import discover_tools, run_tool
from cheating_racer_detect.tracking import Frame
from .road_cues import CrossingHints, road_tracker
from .road_lamps import RearLamps, summarize_lamps
from .road_models import RoadModels
from .road_rear_time import RearHistory
from .road_signals import measure, summarize

LIMIT = 120


def resolution(width, height):
    ratio = min(Fraction(960, max(width, height)), 1)
    w, h = (int(n*ratio)//2*2 for n in (width, height))
    if min(w, h) < 32 or width > 1920 or height > 1080:
        raise AppError('REVIEW_LIMIT', '가로 1920, 세로 1080 이하의 일반 주행 영상이 필요합니다.')
    return w, h


def span(timeline, start, end):
    # Even an omitted end never extends the analysis past LIMIT frames.
    for value in (start, end):
        if value is not None and not re.fullmatch(r'[0-9]{1,6}(?:\.[0-9]{1,12})?', str(value)):
            raise AppError('INVALID_RANGE', '초 단위 숫자를 입력하세요.')
    if end is None:
        start, _ = interval(start, '1000000000')
        first = timeline.lower_bound((timeline.origin+Fraction(start))/timeline.time_base)
        if first >= len(timeline.frames):
            raise AppError('INVALID_RANGE', '시작 시각에 분석할 프레임이 없습니다.')
        item = timeline.frames[min(first+LIMIT, len(timeline.frames))-1]
        finish = (item.pts+item.duration)*timeline.time_base-timeline.origin
        end = Decimal(finish.numerator*10**12//finish.denominator).scaleb(-12)
    start, end = interval(start, end)
    selected = select_frames(timeline, Fraction(start), Fraction(end))
    if (len(selected) > LIMIT or timeline.time_base.denominator > 1_000_000
            or timeline.time_base.numerator > 1_000_000):
        raise AppError('REVIEW_LIMIT', '시간 범위를 120프레임 이내로 줄이세요.')
    return start, end, selected, timeline.lower_bound(selected[0].pts)


def overlay(frame, pixels, tracks, slots, hints):
    import cv2
    import numpy as np

    canvas = np.frombuffer(pixels, np.uint8).reshape(frame.height, frame.width, 3).copy()
    for slot in slots:
        for point in slot.points:
            if point is not None:
                cv2.circle(canvas, tuple(map(round, point)), 2, (46, 200, 255), -1, cv2.LINE_AA)
    for track in tracks:
        if track['state'] != 'observed':
            continue
        x, y, right, bottom = pixel_edges(track['detection_bbox'], 1)
        color = (155, 245, 40)
        cv2.rectangle(canvas, (x, y), (right, bottom), color, 2)
        cv2.putText(canvas, '#'+str(track['identity'][2]), (x, max(14, y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2, cv2.LINE_AA)
    header = f'{float(frame.time):.3f}s    MODEL OBSERVATIONS    SIGNAL UNKNOWN'
    if hints:
        header += '   REVIEW CROSSING'
    bar = np.full((32, frame.width, 3), (36, 27, 19), np.uint8)
    cv2.putText(bar, header, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .47, (245, 245, 245), 1, cv2.LINE_AA)
    return bar.tobytes()+canvas.tobytes()


class RoadObserver:
    """One continuous model and lamp history per analysis."""

    def __init__(self, models, association):
        self.models = models
        self.bridge = DetectorTrackerBridge(models, road_tracker(association), model_alias='yolox-s',
                                            expected_detector_id=models.model_id)
        self.cues = CrossingHints()
        self.lamps = RearLamps()
        self.amber = ()
        self.times = {'detect_track': 0., 'lanes': 0., 'indicators': 0.}

    def observe(self, frame, pixels, image):
        start = perf_counter()
        report = self.bridge.update(frame, pixels)['tracking']
        middle = perf_counter()
        self.times['detect_track'] += middle-start
        observed = [track for track in report['tracks'] if track['state'] == 'observed']
        slots, hints = (), []
        if self.models.lane_id is not None:
            lanes = self.models.boundaries(frame, pixels)
            self.times['lanes'] += perf_counter()-middle
            if lanes.model_id != self.models.lane_id:
                raise ValueError('lane model changed')
            slots = lanes.slots
            hints = self.cues.update(frame, observed, lanes)
        start = perf_counter()
        self.amber = measure(image, (frame.width, frame.height), observed, self.amber)
        rear = self.lamps.update(frame, image, observed, self.amber)
        self.times['indicators'] += perf_counter()-start
        return report, observed, slots, hints, self.amber, rear


def analyze_pixels(models, frames, raw, rendered, progress, association, *, native=None, source_size=None,
                   advisor=None):
    import numpy as np

    observer = RoadObserver(models, association)
    if advisor is not None:
        history = RearHistory()
        observer.times['rear_predictions'] = 0.
    rows, markers = [], []
    width, height = source_size or (frames[0].width, frames[0].height)
    original = native.open('rb') if native else nullcontext()
    with original as full, raw.open('rb') as stream, rendered.open('xb') as output:
        for i, frame in enumerate(frames):
            pixels = stream.read(frame.width*frame.height*3)
            source = full.read(width*height*3) if full else pixels
            image = np.frombuffer(source, np.uint8).reshape(height, width, 3)
            report, observed, slots, hints, amber, rear = observer.observe(frame, pixels, image)
            for hint in hints:
                hint['review_time'] = str(frame.time-frames[0].time)
            markers.extend(hints)
            output.write(overlay(frame, pixels, observed, slots, hints))
            rows.append({'ordinal': frame.ordinal, 'source_pts': frame.pts,
                         'review_time': str(frame.time-frames[0].time),
                         'detections': report['detections'], 'observed': observed,
                         'ambiguities': report['ambiguities'], 'amber': amber, 'rear_lamps': rear,
                         'slots': [{'slot': s.slot, 'points': s.points} for s in slots]})
            if advisor is not None:
                before = perf_counter()
                rows[-1]['rear_predictions'] = advisor.annotate(
                    image, (frame.width, frame.height), observed, frame=frame, history=history)
                observer.times['rear_predictions'] += perf_counter()-before
            progress(i+1, len(frames))
        if stream.read(1) or (full and full.read(1)):
            raise ValueError('unexpected extra pixels')
    return rows, markers, observer.times


def build(source, stage, models, tools, digest, start, end, progress, association, advisor=None):
    video, _, timeline = inspect_source(source, tools, max_axis=1920)
    if _rotation(video):
        raise AppError('UNSUPPORTED_MEDIA', '자동 관측은 회전 메타데이터가 없는 전방 영상을 지원합니다.')
    width, height = resolution(video['width'], video['height'])
    start, end, selected, first = span(timeline, start, end)
    clip = create_clip(source, start, end, stage/'original', tools)
    if clip['source']['sha256'] != digest:
        raise AppError('INPUT_CHANGED', '클립 생성 중 원본이 변경되었습니다.')
    frames = [Frame(digest, video['index'], first+i, item.pts, timeline.time_base,
                    timeline.frames[0].pts, width, height) for i, item in enumerate(selected)]
    raw, rendered = stage/'pixels.bgr', stage/'render.bgr'
    source_size = video['width'], video['height']
    native = stage/'native.bgr' if source_size != (width, height) else None
    trim = f'trim=start_frame={first}:end_frame={first+len(frames)}'
    fmt = ['-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo']
    # Split after trim so the tiny lamp patches and the model always see the same sample.
    if native:
        graph = f'[0:v:0]{trim},split[model][native];[model]scale={width}:{height}:flags=area[scaled]'
        outputs = ['-filter_complex_threads', '1', '-filter_complex', graph,
                   '-map', '[scaled]', *fmt, raw, '-map', '[native]', *fmt, native]
    else:
        outputs = ['-map', '0:v:0', '-vf', trim, *fmt, raw]
    run_tool([tools.ffmpeg, '-nostdin', '-v', 'error', '-n', '-xerror', '-err_detect', 'explode',
              *_input_options(), '-noautorotate', '-i', source, *outputs], timeout=120)
    if (raw.stat().st_size != width*height*3*len(frames)
            or (native and native.stat().st_size != source_size[0]*source_size[1]*3*len(frames))):
        raise AppError('OUTPUT_INVALID', '원본 프레임 수가 일치하지 않습니다.')
    rows, markers, times = analyze_pixels(models, frames, raw, rendered, progress, association,
                                         native=native, source_size=source_size, advisor=advisor)
    before = perf_counter()
    indicators = summarize(rows, markers)
    rear = summarize_lamps(rows, indicators, markers)
    times['indicators'] += perf_counter()-before
    _, denominator, last_ticks = encode_preview(stage, rendered, width, height+32, timeline, selected, tools)
    counts = {'frames': len(rows), 'detections': sum(len(r['detections']) for r in rows),
              'observed': sum(len(r['observed']) for r in rows),
              'tracks': len({tuple(t['identity']) for r in rows for t in r['observed']}),
              'blinking_tracks': sum(i['state'] != 'unknown' for i in indicators),
              'rear_pair_tracks': sum(i['pair_frames'] > 0 for i in rear),
              'bilateral_red_tracks': sum(bool(i['bilateral_red']) for i in rear),
              'lane_frames': sum(any(any(s['points']) for s in r['slots']) for r in rows),
              'ambiguous_components': sum(len(r['ambiguities']) for r in rows)}
    extra = {}
    if advisor is not None:
        extra['rear_predictor'] = advisor.info
        extra['rear_history'] = RearHistory.metadata()
        counts['predicted_pairs'] = sum('centers' in p for row in rows for p in row['rear_predictions'])
        counts['temporal_pairs'] = sum('centers' in p['temporal'] for row in rows for p in row['rear_predictions'])
        counts['history_supported'] = sum(p['temporal']['state'] == 'supported'
                                          for row in rows for p in row['rear_predictions'])
    return {'schema': 'experimental-road-review-v1', 'source_sha256': digest, **extra,
            'source_size': [video['width'], video['height']], 'source_stream': video['index'],
            'source_time_base': str(timeline.time_base), 'source_first_pts': timeline.frames[0].pts,
            'start': format(start.normalize(), 'f'), 'end': format(end.normalize(), 'f'),
            'analysis_size': [width, height],
            'coordinate_space': 'resized_coded_edges_before_32px_header',
            'models': [models.model_id] if models.lane_id is None else [models.model_id, models.lane_id],
            'tracks_only': models.lane_id is None, 'device': models.device, 'association': association,
            'review_sha256': _sha256(stage/'review.mp4'), 'last_duration': str(Fraction(last_ticks, denominator)),
            'indicator_method': 'image-amber-v1', 'indicators': indicators,
            'rear_lamp_method': 'red-pair-v1', 'rear_lamps': rear,
            'signal': 'unknown', 'counts': counts, 'hints': markers, 'frames': rows, 'seconds': times}


def analyze(path, output, models, *, start='0', end=None, tools=None, progress=lambda i, n: None,
            association='strict', advisor=None):
    def review(source, stage, digest):
        return build(source, stage, models, tools or discover_tools(), digest, start, end,
                     progress, association, advisor)
    return run_job(path, output, review, 'analysis.json', raw_files=True)


def run_job(path, output, operation, report_name, *, raw_files=False):
    """Both short review and full scan publish only after the final source check."""
    source = source_path(path)
    output = destination_path(output, source)
    parent = _identity(output.parent)[:2]
    before, digest = _identity(source), _sha256(source)
    stage = Path(tempfile.mkdtemp(dir=output.parent, prefix='.crd-road-', suffix='.partial'))
    owner = _identity(stage)[:2]
    published = False

    def check_owner():
        local_path(stage)
        if _identity(output.parent)[:2] != parent or _identity(stage)[:2] != owner:
            raise AppError('CLEANUP_FAILED', '임시 폴더 소유권을 확인하세요.')

    try:
        with source_session():
            result = operation(source, stage, digest)
        check_owner()
        if raw_files:
            for name in ('pixels.bgr', 'render.bgr'):
                local_path(stage/name).unlink()
            local_path(stage/'native.bgr').unlink(missing_ok=True)
        with (stage/report_name).open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False)
        local_path(source)
        if before != _identity(source) or _sha256(source) != digest:
            raise AppError('INPUT_CHANGED', '분석 중 원본이 변경되었습니다.')
        check_owner()
        _publish(stage, local_path(output))
        published = True
        return result
    finally:
        if not published:
            check_owner()
            shutil.rmtree(stage)


def model_arguments(parser, *, tracking_only_option=True):
    parser.add_argument('--tools', default='.tools', help='trusted local model root')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    if tracking_only_option:
        parser.add_argument('--rear-model', nargs=2, metavar=('FILE', 'SHA256'),
                            help='optional trusted local rear keypoints for review only')
        parser.add_argument('--tracks-only', action='store_true',
                            help='skip lane model and crossing hints for tracking diagnostics')
    parser.add_argument('--association', choices=('strict', 'mutual', 'guarded'), default='strict',
                        help='optional mutual-IoU experiment for ambiguous tracks')
    parser.add_argument('--ffmpeg-dir', type=Path)
    parser.add_argument('--research', action='store_true', required=True,
                        help='confirm authorized local noncommercial research use of these models')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('--start', default='0')
    parser.add_argument('--end', help='exclusive seconds, default up to 120 frames')
    parser.add_argument('--progress', action='store_true', help='write frame progress to stderr')
    args = parser.parse_args()
    try:
        source = source_path(args.source)
        destination_path(args.output, source)
        tools = discover_tools(args.ffmpeg_dir)
        validate_container(source)
        models = RoadModels(args.tools, args.device, tracks_only=args.tracks_only)
        advisor = None
        if args.rear_model:
            from .road_rear import RearAdvisor
            advisor = RearAdvisor(args.rear_model, args.device)
        def progress(i, n):
            if args.progress:
                print(f'FRAME {i} {n}', file=sys.stderr, flush=True)
        result = analyze(source, args.output, models, start=args.start, end=args.end, tools=tools,
                         progress=progress, association=args.association, advisor=advisor)
        summary = {k: result[k] for k in ('tracks_only', 'counts', 'hints', 'signal', 'seconds')}
        summary['blinks'] = [i for i in result['indicators'] if i['state'] != 'unknown']
        summary['rear_lamps'] = [i for i in result['rear_lamps'] if i['pair_frames']]
        print(json.dumps(summary))
    except AppError as error:
        print(error.code, error.message, file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, ImportError, MemoryError):
        print('ANALYSIS_FAILED: check model environment, available memory and output storage', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

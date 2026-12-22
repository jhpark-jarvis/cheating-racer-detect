"""Scan a full local drive and export merged, unannotated crossing-review clips."""
import argparse
from collections import deque
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

from cheating_racer_detect.errors import AppError
from cheating_racer_detect.media import _input_options, _rotation, validate_container
from cheating_racer_detect.paths import destination_path, source_path
from cheating_racer_detect.service import create_clip
from cheating_racer_detect.source import inspect_source
from cheating_racer_detect.tools import discover_tools
from cheating_racer_detect.tracking import Frame
from .road_lamps import summarize_lamps
from .road_models import RoadModels
from .road_review import RoadObserver, model_arguments, resolution, run_job
from .road_signals import summarize


def _stream(source, tools, native, scaled, count, consume):
    """One pipe, one record per PTS. No raw video retained on disk."""
    import numpy as np

    width, height = native
    w, h = scaled
    args = [tools.ffmpeg, '-v', 'error', '-nostdin', '-xerror', '-err_detect', 'explode',
            *_input_options(), '-noautorotate', '-i', source]
    if native == scaled:
        args.extend(['-map', '0:v:0'])
    else:
        # Stack two views of the same decoded frame. Crop padding only after the read.
        graph = (f'[0:v:0]split[model][original];[model]scale={w}:{h}:flags=area,'
                 f'format=bgr24,pad={width}:{h}:0:0[m];[original]format=bgr24[n];[n][m]vstack[pair]')
        args.extend(['-filter_complex_threads', '1', '-filter_complex', graph, '-map', '[pair]'])
    args.extend(['-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'])
    rows = height if native == scaled else height+h
    size = width*rows*3
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
        try:
            for i in range(count):
                record = child.stdout.read(size)
                if len(record) != size:
                    raise AppError('OUTPUT_INVALID', '영상 프레임을 끝까지 읽을 수 없습니다.')
                image = np.frombuffer(record, np.uint8).reshape(rows, width, 3)
                pixels = record if native == scaled else image[height:, :w].tobytes()
                consume(i, pixels, image[:height])
            if child.stdout.read(1) or child.wait():
                raise AppError('OUTPUT_INVALID', '디코딩 결과가 원본 시간축과 일치하지 않습니다.')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def windows(hints, end):
    """Merge touching ranges while preserving each source hint and its index."""
    groups = []
    for i, hint in sorted(enumerate(hints), key=lambda item: Fraction(item[1]['source_time'])):
        t = Fraction(hint['source_time'])
        start, stop = max(Fraction(0), t-4), min(end, t+2)
        if groups and start <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], stop)
            groups[-1][2].append(i)
        else:
            groups.append([start, stop, [i]])
    return groups


def _seconds(value):
    # Round down by less than one input tick so a boundary PTS stays included/excluded.
    return Decimal(value.numerator*10**12//value.denominator).scaleb(-12)


def _index(stage, report):
    # Local file URLs cannot fetch adjacent JSON reliably. Embed only generated data.
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False).replace('<', r'\u003c')
    with (stage/'index.html').open('x', encoding='utf8') as stream:
        stream.write(template.replace('__REPORT__', payload))


def scan(path, output, models, *, tools=None, association='strict', progress=lambda i, n: None):
    if models.lane_id is None:
        raise AppError('INVALID_ARGUMENT', '전체 영상의 경계 통과 탐색에는 차선 모델이 필요합니다.')
    tools = tools or discover_tools()

    def process(source, stage, digest):
        video, _, timeline = inspect_source(source, tools, max_axis=1920)
        if _rotation(video):
            raise AppError('UNSUPPORTED_MEDIA', '회전 메타데이터가 없는 전방 영상이 필요합니다.')
        if max(timeline.time_base.numerator, timeline.time_base.denominator) > 1_000_000:
            raise AppError('REVIEW_LIMIT', '지원하는 원본 시간축 범위를 벗어났습니다.')
        native = (video['width'], video['height'])
        scaled = resolution(*native)
        observer = RoadObserver(models, association)
        history, hints = deque(), []
        count = len(timeline.frames)

        def consume(i, pixels, image):
            frame = Frame(digest, video['index'], i, timeline.frames[i].pts, timeline.time_base,
                          timeline.frames[0].pts, *scaled)
            _, observed, _, events, amber, lamps = observer.observe(frame, pixels, image)
            while history and frame.time-history[0]['review_time'] > 4:
                history.popleft()
            boxes = {tuple(t['identity']): t['detection_bbox'] for t in observed}
            history.append(dict(ordinal=i, review_time=frame.time, amber=amber,
                                rear_lamps=lamps, boxes=boxes))
            if events:
                # Snapshot at confirmation. No evidence from later frames or the clip export.
                indicators = summarize(history, events)
                summarize_lamps(history, indicators, events)
                for event in events:
                    event['source_pts'] = frame.pts
                    event['window_frames'] = len(history)
                    key = tuple(event['identity'])
                    positions = []
                    for row in reversed(history):
                        if key not in row['boxes']:
                            break
                        positions.append([str(row['review_time']), row['boxes'][key]])
                    event['positions'] = positions[::-1]
                hints.extend(events)
            progress(i+1, count)

        _stream(source, tools, native, scaled, count, consume)
        clips = []
        for idx, (start, end, indices) in enumerate(windows(hints, timeline.end)):
            name = f'crossing-{idx+1:04}'
            a, b = _seconds(start), _seconds(end)
            result = create_clip(source, a, b, stage/name, tools)
            if result['source']['sha256'] != digest:
                raise AppError('INPUT_CHANGED', '클립 생성 도중 원본이 변경되었습니다.')
            selection = result['media']['selection']
            origin = Fraction(result['media']['extraction']['output_origin_source_rational']) - timeline.origin
            for i in indices:
                if hints[i]['source_pts'] not in selection['source_pts']:
                    raise AppError('OUTPUT_INVALID', '추출한 클립에 검토 시점이 없습니다.')
            clips.append(dict(path=name+'/clip.mp4', first=format(a, 'f'), end=format(b, 'f'),
                              origin=str(origin), hint_indices=indices))
        report = dict(schema='experimental-road-scan-v1', source_sha256=digest,
                      source_stream=video['index'], source_size=list(native), analysis_size=list(scaled),
                      source_first_pts=timeline.frames[0].pts, source_time_base=str(timeline.time_base),
                      frames=count, models=[models.model_id, models.lane_id], device=models.device,
                      association=association, signal='unknown', hints=hints, clips=clips,
                      indicator_method='image-amber-v1', rear_lamp_method='red-pair-v1')
        _index(stage, report)
        return report

    return run_job(path, output, process, 'scan.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser, tracking_only_option=False)
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    try:
        source = source_path(args.source)
        destination_path(args.output, source)
        tools = discover_tools(args.ffmpeg_dir)
        validate_container(source)
        models = RoadModels(args.tools, args.device)

        def progress(i, n):
            if args.progress and (i == n or i % 20 == 0):
                print(f'FRAME {i} {n}', file=sys.stderr, flush=True)

        result = scan(source, args.output, models, tools=tools, association=args.association, progress=progress)
        print(json.dumps(dict(frames=result['frames'], candidates=len(result['hints']), clips=result['clips'])))
    except AppError as error:
        print(error.code, error.message, file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, ImportError, MemoryError):
        print('SCAN_FAILED: check media, model environment, memory and storage', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

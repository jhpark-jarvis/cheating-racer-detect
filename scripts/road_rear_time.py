"""Causal support for rear-view suggestions. Never synthesizes a missing measurement."""
from dataclasses import dataclass
from fractions import Fraction
from math import dist
from statistics import median

from .road_rear import THRESHOLD, valid_pair
from .road_signals import MAX_STEP

WINDOW = Fraction(4)
LOCAL = Fraction(1, 5)
MIN_SPAN = Fraction(1, 10)
MIN_SCORE = .20
MAX_SHIFT = .12
MAX_COLOR_CHANGE = 32
MIN_CORRELATION = .5


@dataclass(frozen=True)
class _Sample:
    time: Fraction
    pts: int
    box: tuple
    points: tuple
    strong: bool
    appearance: bytes


def _same_appearance(a, b):
    # Compare the central BGR thumbnails, including spatial structure. A flat
    # patch has no reliable correlation and cannot establish continuity.
    x, y = a.appearance, b.appearance
    n = len(x)
    if sum(abs(i-j) for i, j in zip(x, y, strict=True)) > MAX_COLOR_CHANGE*n:
        return False
    sx, sy = sum(x), sum(y)
    xx = n*sum(i*i for i in x)-sx*sx
    yy = n*sum(j*j for j in y)-sy*sy
    xy = n*sum(i*j for i, j in zip(x, y))-sx*sy
    return xx > 0 and yy > 0 and xy >= MIN_CORRELATION*(xx*yy)**.5


def _compatible(a, b):
    return all(dist(u, v) <= MAX_SHIFT for u, v in zip(a, b, strict=True))


def _same_box(a, b):
    x, y, r, d = a
    u, v, s, t = b
    if any(max(i, j) > 1.3*min(i, j) for i, j in ((r-x, s-u), (d-y, t-v))):
        return False
    intersection = max(0, min(r, s)-max(x, u))*max(0, min(d, t)-max(y, v))
    return 3*intersection >= (r-x)*(d-y)+(s-u)*(t-v)  # IoU >= 0.5


def _covered(key, box, points, boxes):
    x, y, r, d = box
    for u, v in points:
        px, py = x+u*(r-x), y+v*(d-y)
        if any(tuple(other) != key and a <= px < c and b <= py < e
               for other, (a, b, c, e) in boxes):
            return True
    return False


def _smooth(samples):
    current = samples[-1]
    recent = [s for s in samples if current.time-s.time <= LOCAL
              and _compatible(s.points, current.points)
              and (s is current or _same_appearance(s, current))]
    if len(recent) < 3 or current.time-recent[0].time < MIN_SPAN:
        return [list(p) for p in current.points], 1
    # Keep half of the current measurement to limit lag during lateral motion.
    pair = [[(value+median(s.points[side][axis] for s in recent))/2
             for axis, value in enumerate(point)] for side, point in enumerate(current.points)]
    return pair, len(recent)


def _unknown(reason):
    return {'state': 'unknown', 'reason': reason}


class RearHistory:
    """Clip-local state. Only raw high scores can support a later low score."""

    def __init__(self):
        self.previous = None
        self.active = {}

    @staticmethod
    def metadata():
        return {'method': 'rear-history-v1', 'window_seconds': str(WINDOW), 'local_seconds': str(LOCAL),
                'max_step_seconds': str(MAX_STEP), 'min_span_seconds': str(MIN_SPAN),
                'anchor_score': THRESHOLD, 'min_score': MIN_SCORE, 'max_shift': MAX_SHIFT,
                'max_color_change': MAX_COLOR_CHANGE, 'min_correlation': MIN_CORRELATION}

    def update(self, frame, records, boxes, native_size):
        previous, prior = self.previous, self.active
        self.previous, self.active = None, {}
        if previous is not None:
            last, size = previous
            if (size != native_size or frame.key != last.key or frame.time_base != last.time_base
                    or frame.first_pts != last.first_pts or frame.ordinal != last.ordinal+1
                    or not 0 < frame.time-last.time <= MAX_STEP):
                prior = {}
        results, current = [], {}
        seen = set()
        for record in records:
            key = tuple(record['identity'])
            if key in seen:
                raise ValueError('duplicate rear track')
            seen.add(key)
            box = tuple(record['native_box'])
            points = record.get('peaks')
            if points is None:
                results.append(_unknown(record['reason']))
                continue
            if not valid_pair(points):
                results.append(_unknown('geometry'))
                continue
            if record['score'] < MIN_SCORE:
                results.append(_unknown('low_score'))
                continue
            if _covered(key, box, points, boxes):
                results.append(_unknown('overlap'))
                continue

            sample = _Sample(frame.time, frame.pts, box, tuple(map(tuple, points)),
                             record['score'] >= THRESHOLD, record['appearance'])
            samples = [s for s in prior.get(key, ()) if frame.time-s.time <= WINDOW]
            reset = None
            if samples and (not _same_box(samples[-1].box, box)
                            or not _compatible(samples[-1].points, points)):
                reset = 'position_change'
            elif samples and not _same_appearance(samples[-1], sample):
                reset = 'appearance_change'
            if reset:
                samples = []
            samples.append(sample)
            anchors = [s for s in samples if s.strong and _compatible(s.points, points)
                       and (s is sample or _same_appearance(s, sample))]
            if not sample.strong and (len(anchors) < 2 or anchors[-1].time-anchors[0].time < MIN_SPAN):
                current[key] = samples
                results.append(_unknown(reset or 'insufficient_support'))
                continue
            pair, count = _smooth(samples)
            if not valid_pair(pair) or _covered(key, box, pair, boxes):
                results.append(_unknown('unstable'))
                continue
            current[key] = samples
            results.append({'state': 'direct' if sample.strong else 'supported', 'centers': pair,
                            'samples': count, 'anchors': len(anchors),
                            'first_anchor_pts': anchors[0].pts, 'last_anchor_pts': anchors[-1].pts})
        self.previous, self.active = (frame, native_size), current
        return results

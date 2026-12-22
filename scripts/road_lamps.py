"""Conservative rear-lamp geometry for local review. No physical signal verdict."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from .road_signals import MAX_STEP, SIDES, native_boxes


def _center(region):
    x, y, r, d = region['box']
    return (x+r)/2, (y+d)/2


def _regions(image, box, others):
    import cv2

    x, y, right, bottom = box
    w, h = right-x, bottom-y
    if w < 80 or h < 36:
        return {'reason': 'too_small'}
    top = round(.10*h)
    b, g, r = image[y+top:y+round(.66*h), x:right].astype('int16').transpose(2, 0, 1)
    red = (r > 44) & (r-g > 17) & (r-b > 10) & (4*r > 5*g) & (g-b < 32)
    if red.mean() > .16:
        return {'reason': 'diffuse_red'}
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype('uint8'))
    spots = []
    for label, (u, v, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if (area < max(6, .0004*w*h) or min(width, height) < 2
                or width > .32*w or height > .25*h or area < width*height*.18):
            continue
        # A fragment cut by the vehicle box can belong to the background.
        if u == 0 or u+width == w:
            continue
        a, b0, c, d = x+u, y+top+v, x+u+width, y+top+v+height
        if any(a < rr and c > xx and b0 < dd and d > yy for xx, yy, rr, dd in others):
            continue
        region = (slice(v, v+height), slice(u, u+width))
        bright = (labels[region] == label) & (r[region] >= 150) & (r[region]-g[region] >= 40)
        rect = (u/w, (top+v)/h, (u+width)/w, (top+v+height)/h)
        spots.append({'box': [round(z, 5) for z in rect], 'pixels': area,
                      'bright': int(bright.sum()) >= max(3, .04*area)})
        if len(spots) > 12:
            return {'reason': 'clutter'}
    # Use the two components' separation, not the vehicle-box midpoint, for oblique views.
    pairs = []
    for left, right in combinations(sorted(spots, key=_center), 2):
        lx, ly = _center(left)
        rx, ry = _center(right)
        small, large = sorted((left['pixels'], right['pixels']))
        if (.43 <= rx-lx <= .91 and .02 <= lx and rx <= .98
                and .21 <= min(ly, ry) and max(ly, ry) <= .61 and abs(ly-ry) <= .095
                and small >= .08*large):
            pairs.append((small*large, left, right))
    if not pairs:
        return {'reason': 'no_pair'}
    pairs.sort(key=lambda p: p[0], reverse=True)
    weight, left, right = pairs[0]
    if len(pairs) > 1 and pairs[1][0] >= .65*weight:
        return {'reason': 'competing_pairs'}
    lx, ly = _center(left)
    rx, ry = _center(right)
    high = [spot for spot in spots if spot['bright']
            and abs(_center(spot)[0]-(lx+rx)/2) < .12
            and _center(spot)[1] < min(ly, ry)-.035]
    return dict(left=left, right=right, upper=high[0] if len(high) == 1 else None)


def _aligned(a, b):
    return all(abs(u-v) <= .08 for side in SIDES
               for u, v in zip(_center(a[side]), _center(b[side])))


class RearLamps:
    """One instance per selected clip. Only past observations can support a frame."""

    def __init__(self):
        self.previous = None
        self.active = {}

    def update(self, frame, image, tracks, amber):
        previous, prior = self.previous, self.active
        self.previous, self.active = None, {}
        if (previous is None or previous.key != frame.key or frame.ordinal != previous.ordinal+1
                or frame.first_pts != previous.first_pts or frame.time_base != previous.time_base
                or not 0 < frame.time-previous.time <= MAX_STEP):
            prior = {}
        observed, boxes = native_boxes(image, (frame.width, frame.height), tracks)
        records, current = [], {}
        for i, (track, sample) in enumerate(zip(observed, amber, strict=True)):
            identity = track['identity']
            if identity != sample['identity']:
                raise ValueError('lamp observations out of order')
            key = tuple(identity)
            if sample.get('reason') in ('light_change', 'overlap', 'dark', 'diffuse', 'too_small'):
                result = {'reason': sample['reason']}
            else:
                result = _regions(image, boxes[i], boxes[:i]+boxes[i+1:])
            if 'reason' not in result:
                start, count, last = prior.get(key, (frame.time, 0, result))
                if not _aligned(last, result):
                    start, count = frame.time, 0
                current[key] = (start, count+1, result)
                if count < 2 or frame.time-start < Fraction(1, 10):
                    result = {'reason': 'unstable'}
                else:
                    result['since'] = str(start)
            records.append(dict(identity=identity, **result))
        self.previous, self.active = frame, current
        return records


def _near(point, lamp):
    x, y, r, d = lamp['box']
    u, v = point
    return x-.065 <= u <= r+.065 and y-.085 <= v <= d+.085


def _link(samples, side, bounds):
    start, end = map(Fraction, bounds)
    other = 'right' if side == 'left' else 'left'
    votes = Counter()
    segments = set()
    for time, pair, amber in samples:
        if start <= time < end and side in amber:
            segments.add(pair['since'])
            pos = amber[side]['center']
            if _near(pos, pair[side]):
                votes['same'] += 1
            elif _near(pos, pair[other]):
                votes['opposite'] += 1
            else:
                votes['outside'] += 1
    if len(votes) > 1:
        return 'mixed'
    return next(iter(votes)) if len(segments) == 1 and sum(votes.values()) >= 2 else 'unknown'


def _summary(indicator, samples):
    # Endpoints below are observed frames, not estimates of switch-on/off time.
    groups = []
    for index, (time, pair, _) in enumerate(samples):
        if not all(pair[s]['bright'] for s in SIDES):
            continue
        if (groups and groups[-1]['since'] == pair['since']
                and groups[-1]['index'] == index-1):
            groups[-1]['last'] = time
            groups[-1]['index'] = index
            groups[-1]['upper'] += int(pair['upper'] is not None)
        else:
            groups.append(dict(first=time, last=time, since=pair['since'], index=index,
                               upper=int(pair['upper'] is not None)))
    red = [dict(first=str(g['first']), last=str(g['last']), upper_frames=g['upper'])
           for g in groups if g['last']-g['first'] >= Fraction(1, 10)]
    links = {s: [_link(samples, s, span) for span in indicator['pulses'][s]] for s in SIDES}
    return dict(identity=indicator['identity'], pair_frames=len(samples),
                first=str(samples[0][0]) if samples else None, bilateral_red=red, amber_links=links)


def summarize_lamps(rows, indicators, hints):
    by_id = defaultdict(list)
    for row in rows:
        time = Fraction(row['review_time'])
        for pair, amber in zip(row['rear_lamps'], row['amber'], strict=True):
            if 'reason' not in pair:
                by_id[tuple(pair['identity'])].append((time, pair, amber))
        for hint in hints:
            if hint['source_ordinal'] == row['ordinal']:
                past = by_id[tuple(hint['identity'])]
                hint['rear_lamps'] = _summary(hint['indicator'], [s for s in past if time-s[0] <= 4])
    return [_summary(i, by_id[tuple(i['identity'])]) for i in indicators]

"""Image-side amber observations. No vehicle pose, off state or violation inference."""
from collections import Counter
from fractions import Fraction

SIDES = ('left', 'right')
MAX_STEP = Fraction(3, 20)


def _patches(image, box, others, previous):
    import cv2

    x, y, right, bottom = box
    w, h = right-x, bottom-y
    if w < 80 or h < 36:
        return {'reason': 'too_small'}
    top = y+round(.2*h)
    b, g, r = image[top:y+round(.75*h), x:right].astype('int16').transpose(2, 0, 1)
    level = round(float(g.mean()))
    if (r > 60).mean() < .05:
        return {'reason': 'dark'}
    if previous is not None and abs(level-previous) > 30:
        return {'reason': 'light_change', 'level': level}
    mask = (r > 155) & (r-b > 65) & (g-b > 30) & (2*g > r) & (r-g > 15)
    if mask.mean() > .08:
        return {'reason': 'diffuse'}
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    result = {'level': level}
    for (_, _, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if area < 3 or min(width, height) < 2:
            continue
        u, v = (cx+.5)/w, (top-y+cy+.5)/h
        if not .03 < u < .97 or abs(u-.5) < .02:
            continue
        if width > w*.22 or height > h*.24:
            return {'reason': 'diffuse'}
        if any(a <= x+cx < c and b0 <= top+cy < d for a, b0, c, d in others):
            return {'reason': 'overlap'}
        side = 'left' if u < .5 else 'right'
        if side in result:
            return {'reason': 'competing'}
        result[side] = {'center': [round(float(u), 5), round(float(v), 5)], 'pixels': int(area)}
    return result


def native_boxes(image, analysis_size, tracks):
    """Map observed detector boxes to half-open edges on the native raster."""
    height, width = image.shape[:2]
    aw, ah = analysis_size
    observed = [t for t in tracks if t['state'] == 'observed']
    boxes = [tuple(max(0, min(limit, round(value*limit/axis)))
                   for value, limit, axis in zip(t['detection_bbox'], (width, height)*2, (aw, ah)*2))
             for t in observed]
    return observed, boxes


def measure(image, analysis_size, tracks, previous=()):
    """Measure amber patches. Centers use fractions of the rounded vehicle box."""
    observed, boxes = native_boxes(image, analysis_size, tracks)
    levels = {tuple(obs['identity']): obs.get('level') for obs in previous}
    samples = []
    for i, track in enumerate(observed):
        key = track['identity']
        sample = _patches(image, boxes[i], boxes[:i]+boxes[i+1:], levels.get(tuple(key)))
        samples.append(dict(identity=key, **sample))
    return samples


def _near(a, b):
    return abs(a[0]-b[0]) <= .14 and abs(a[1]-b[1]) <= .12


def _pulses(run, side):
    # The two bounding samples must both be observed without this patch.
    pulses, start = [], None
    for i, (time, obs) in enumerate(run):
        if side in obs:
            if start is None:
                start = i
            continue
        if start is not None:
            onset = run[start][0]
            centers = [o[side]['center'] for _, o in run[start:i]]
            if (start and i-start >= 2 and Fraction(1, 10) <= time-onset <= Fraction(13, 20)
                    and all(_near(centers[0], c) for c in centers)):
                pulses.append((onset, time, centers[0]))
            else:
                pulses.append(None)  # never join across a transient or a partial pulse
            start = None
    return pulses


def _trains(run, side):
    chain = []
    for pulse in _pulses(run, side)+[None]:
        if chain:
            onset, end, center = chain[-1]
            if (pulse is None or not _near(center, pulse[2])
                    or not Fraction(9, 20) <= pulse[0]-onset <= Fraction(11, 10)
                    or not Fraction(1, 10) <= pulse[0]-end <= Fraction(17, 20)):
                if len(chain) >= 2:
                    yield chain
                chain = []
        if pulse is not None:
            chain.append(pulse)


def _summary(identity, runs, reasons, until=None):
    # At a crossing only the current continuous segment up to confirmation is eligible.
    pulses = {s: [] for s in SIDES}
    for run in runs:
        for side in SIDES:
            for train in _trains(run, side):
                if until is None or until-train[-1][1] <= 1:
                    pulses[side].extend([str(a), str(b)] for a, b, _ in train)
    left, right = pulses['left'], pulses['right']
    state, reason = 'unknown', 'no_repeat'
    if left and right:
        if len(left) == len(right) and all(abs(Fraction(a[0])-Fraction(b[0])) <= MAX_STEP
                                          for a, b in zip(left, right)):
            state, reason = 'both_blink_candidate', 'synchronous'
        else:
            reason = 'mixed_sides'
    elif left or right:
        state = 'left_blink_candidate' if left else 'right_blink_candidate'
        reason = 'repeated'
    elif not runs:
        reason = reasons.most_common(1)[0][0] if reasons else 'not_observed'
    elif max(map(len, runs)) < 7:
        reason = 'short_run'
    return dict(identity=list(identity), state=state, reason=reason, pulses=pulses,
                excluded=dict(reasons))


def summarize(rows, hints):
    """Summarize one bounded clip. Keep hint snapshots independent of later frames."""
    histories, active, exclusions = {}, {}, {}
    previous = None
    by_ordinal = {}
    for hint in hints:
        by_ordinal.setdefault(hint['source_ordinal'], []).append(hint)
    for row in rows:
        ordinal, time = row['ordinal'], Fraction(row['review_time'])
        if previous is not None:
            index, last = previous
            if ordinal != index+1 or not 0 < time-last <= MAX_STEP:
                active.clear()
        previous = ordinal, time
        current = {}
        for sample in row['amber']:
            key = tuple(sample['identity'])
            runs = histories.setdefault(key, [])
            reasons = exclusions.setdefault(key, Counter())
            if 'reason' in sample:
                reasons[sample['reason']] += 1
                continue
            if key not in active:
                runs.append([])
            runs[-1].append((time, sample))
            current[key] = runs[-1]
        active = current
        for hint in by_ordinal.get(ordinal, []):
            key = tuple(hint['identity'])
            run = [p for p in active.get(key, []) if time-p[0] <= 4]
            current_reasons = Counter(o['reason'] for o in row['amber']
                                      if 'reason' in o and tuple(o['identity']) == key)
            hint['indicator'] = _summary(key, [run] if run else [], current_reasons, time)
    return [_summary(key, runs, exclusions[key]) for key, runs in histories.items()]

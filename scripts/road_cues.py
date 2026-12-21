"""Review hints from observed boxes and adjacent model anchors, never event verdicts."""
from fractions import Fraction

from cheating_racer_detect.tracking import MotionConfig, Policy


def tracking_policy():
    return Policy(Fraction(3, 5), Fraction(3, 5), .2, .7, .2, .95, (2, 5, 7),
                  MotionConfig((4, 4, .02, .02), (.25, .25, .0025, .0025),
                               (1, 1, .1, .1, 100, 100, 1, 1)))


def section_x(points, y):
    hits = []
    for a, b in zip(points, points[1:]):
        if a is not None and b is not None and a[1] <= y < b[1]:
            hits.append(a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))
    return hits[0] if len(hits) == 1 else None


class CrossingHints:
    """Hysteresis on image-plane distance in box widths. Reset on lost support."""

    def __init__(self):
        self.previous = {}

    def update(self, frame, tracks, lanes):
        if lanes.frame != frame or lanes.rotation_cw:
            raise ValueError('expected current unrotated frame')
        current, hints = {}, []
        for track in tracks:
            if track['state'] != 'observed':
                continue
            x1, _, x2, y = track['detection_bbox']
            width = x2-x1
            if width < 20 or y >= frame.height:
                continue
            for slot in lanes.slots:
                if slot.axis != 'row':
                    continue
                x = section_x(slot.points, y)
                if x is None:
                    continue
                key = (*track['identity'], slot.slot)
                distance = ((x1+x2)*.5-x)/width
                old = self.previous.get(key)
                if old:
                    last, previous, side, count, established, since = old
                    if (frame.key != last.key or frame.ordinal != last.ordinal+1
                            or frame.time_base != last.time_base or frame.first_pts != last.first_pts
                            or not 0 < frame.time-last.time <= Fraction(1, 4)
                            or abs(distance-previous) > .5):
                        old = None
                if old is None:
                    side, count, established, since = 0, 0, 0, frame.time
                sign = 1 if distance >= .12 else -1 if distance <= -.12 else 0
                if sign != side:
                    side, count, since = sign, 0, frame.time
                count += 1
                if sign and count >= 3 and frame.time-since >= Fraction(1, 10):
                    if established and established != sign:
                        hints.append({'kind': 'relative_crossing', 'identity': track['identity'],
                                      'slot': slot.slot, 'direction': 'right' if sign > 0 else 'left',
                                      'source_ordinal': frame.ordinal, 'source_time': str(frame.time),
                                      'signal': 'unknown'})
                    established = sign
                current[key] = (frame, distance, side, count, established, since)
        self.previous = current
        return hints

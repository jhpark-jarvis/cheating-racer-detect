"""Review hints from observed boxes and adjacent model anchors, never event verdicts."""
from fractions import Fraction
from itertools import islice

from cheating_racer_detect.tracking import MotionConfig, Policy, Tracker
from cheating_racer_detect.tracking.tracker import overlap


def tracking_policy():
    return Policy(Fraction(3, 5), Fraction(3, 5), .2, .7, .2, .95, (2, 5, 7),
                  MotionConfig((4, 4, .02, .02), (.25, .25, .0025, .0025),
                               (1, 1, .1, .1, 100, 100, 1, 1)))


def _winner(neighbors):
    ranked = sorted(neighbors, reverse=True)
    if not ranked or ranked[0][0] < .5:
        return None
    if len(ranked) > 1 and ranked[0][0]-ranked[1][0] < .2:
        return None
    return ranked[0][1]


class _ReviewTracker(Tracker):
    """Experimental component split, confined to the road-review scripts.

    Keep native time, class, duplicate and minimum-IoU gates. Use the
    current detector batch only while resolving connected components.
    """

    def update(self, frame, detections):
        try:
            values = tuple(islice(detections, self.policy.max_detections+1))
            self._incoming = {item.index: item for item in values}
            self._now = frame.time
            return super().update(frame, values)
        except BaseException:
            self.reset('failed_update')
            raise
        finally:
            self._incoming = {}


class _MutualTracker(_ReviewTracker):
    def _components(self, edges):
        allowed = set(edges)
        for keys, indices in super()._components(allowed):
            if (len(keys) < 2 or len(keys) != len(indices) or keys[0] < 0
                    or any(self._now-self._tracks[k].last_observed > Fraction(1, 4) for k in keys)):
                yield keys, indices
                continue
            rows = {k: [] for k in keys}
            columns = {i: [] for i in indices}
            for k in keys:
                predicted = self._tracks[k].motion.box
                for i in indices:
                    if (k, i) in allowed:
                        iou = overlap(predicted, self._incoming[i].box)
                        rows[k].append((iou, i))
                        columns[i].append((iou, k))
            pairs = [(k, _winner(rows[k])) for k in keys]
            if all(i is not None and _winner(columns[i]) == k for k, i in pairs):
                for k, i in pairs:
                    yield [k], [i]
            else:
                yield keys, indices


class _GuardedTracker(_ReviewTracker):
    """Resolve only one fresh track against a single strong and weaker boxes."""

    def _components(self, edges):
        # Start from the original graph. Multi-track conflicts stay strict.
        for keys, indices in super()._components(edges):
            if len(keys) == 1 and keys[0] > 0 and len(indices) > 1:
                chosen = self._choose(self._tracks[keys[0]], indices)
                if chosen is not None:
                    # Other detections are below the birth threshold and stay
                    # in the detector report without creating observations.
                    yield keys, [chosen]
                    continue
            yield keys, indices

    def _choose(self, track, indices):
        if self._now-track.last_observed > Fraction(1, 4):
            return None
        strong = [i for i in indices if self._incoming[i].score >= self.policy.new_score]
        if len(strong) != 1:
            return None
        best = strong[0]
        box = self._incoming[best].box
        if box.x2-box.x1 < 64:
            return None
        ranked = [(overlap(track.motion.box, self._incoming[i].box), i) for i in indices]
        if max(ranked)[0] >= .7 and _winner(ranked) == best:
            return best
        return None


def road_tracker(association):
    if association == 'strict':
        return Tracker(tracking_policy())
    if association == 'mutual':
        return _MutualTracker(tracking_policy())
    if association == 'guarded':
        return _GuardedTracker(tracking_policy())
    raise ValueError('unknown association policy')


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

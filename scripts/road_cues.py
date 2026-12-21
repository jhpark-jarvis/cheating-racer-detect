"""Review hints from observed boxes and adjacent model anchors, never event verdicts."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice

from cheating_racer_detect.tracking import Frame, MotionConfig, Policy, Tracker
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


@dataclass(frozen=True)
class _Sample:
    frame: Frame
    center: float
    bottom: float
    width: float
    distance: float

    def follows(self, old):
        a, b = old.frame, self.frame
        return (a.key == b.key and b.ordinal == a.ordinal+1 and b.time_base == a.time_base
                and b.first_pts == a.first_pts and 0 < b.time-a.time <= Fraction(1, 4))

    def steady_box(self, old):
        return (.8 <= self.width/old.width <= 1.25
                and abs(self.center-old.center) <= .2*old.width
                and abs(self.bottom-old.bottom) <= .2*old.width)


@dataclass(frozen=True)
class _Side:
    last: _Sample
    sign: int
    count: int
    since: Fraction
    established: int
    pending: _Sample | None = None
    rejected: Frame | None = None


def _advance(old, sample):
    """Reject one isolated jump near the boundary only after the next observation.

    A missing vehicle, anchor or frame never enters this path. Count the new
    side from scratch. No synthesized coordinate or retroactive timestamp.
    """
    distance = sample.distance
    time = sample.frame.time
    if old and (not sample.follows(old.last) or (old.rejected and time-old.rejected.time > 1)):
        old = None
    if old and old.pending:
        prior = old.pending
        if (time-prior.frame.time > Fraction(1, 4) or not sample.steady_box(old.last)
                or abs(distance-old.last.distance) <= .5 or abs(distance-prior.distance) > .12):
            old = None
    elif old and abs(distance-old.last.distance) > .5:
        if (old.established and old.rejected is None and abs(old.last.distance) < .12
                and sample.steady_box(old.last)):
            return _Side(sample, 0, 0, time, old.established, old.last, sample.frame), False
        old = None
    sign = 1 if distance >= .12 else -1 if distance <= -.12 else 0
    count, since = (old.count+1, old.since) if old and old.sign == sign else (1, time)
    established = old.established if old else 0
    rejected = old.rejected if old else None
    stable = sign != 0 and count >= 3 and time-since >= Fraction(1, 10)
    crossing = stable and established == -sign
    if stable:
        established = sign
        rejected = None
    return _Side(sample, sign, count, since, established, rejected=rejected), crossing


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
                sample = _Sample(frame, (x1+x2)*.5, y, width, distance)
                state, crossing = _advance(old, sample)
                current[key] = state
                if crossing:
                    hint = {'kind': 'relative_crossing', 'identity': track['identity'],
                            'slot': slot.slot, 'direction': 'right' if state.sign > 0 else 'left',
                            'source_ordinal': frame.ordinal, 'source_time': str(frame.time),
                            'signal': 'unknown'}
                    if old.rejected is not None:
                        hint['rejected_ordinal'] = old.rejected.ordinal
                    hints.append(hint)
        self.previous = current
        return hints

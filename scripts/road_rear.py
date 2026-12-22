"""Optional review annotations only. Never contribute to a signal or crossing decision."""
import re

from cheating_racer_detect.errors import AppError
from cheating_racer_detect.paths import local_path
from .road_signals import native_boxes

THRESHOLD = .90


def configuration(option):
    if option is None:
        return None
    path, digest = option
    path = local_path(path)
    if not re.fullmatch('[0-9a-f]{64}', digest) or not path.is_file():
        raise AppError('MODEL_DIGEST', '후면 모델 경로와 SHA-256을 확인하세요.')
    return path, digest


def ineligible(box, width, height):
    x, y, right, bottom = box
    if right-x < 80 or bottom-y < 36:
        return 'too_small'
    if x == 0 or y == 0 or right == width or bottom == height:
        return 'edge'
    return None


def suggestion(score, points):
    if score < THRESHOLD:
        return {'reason': 'low_score'}
    (lx, ly), (rx, ry) = points
    if rx-lx < .30 or abs(ly-ry) > .15:
        return {'reason': 'geometry'}
    return {'centers': points}


class RearAdvisor:
    def __init__(self, option, device):
        from .rear_model import load_model

        path, digest = configuration(option)
        try:
            self.model = load_model(path, digest, device)
        except ValueError:
            raise AppError('MODEL_DIGEST', '후면 모델 파일을 확인하세요.') from None
        self.info = {'method': 'rear-keypoints-v1', 'sha256': digest, 'min_score': THRESHOLD,
                     'space': 'relative_to_rounded_native_box'}

    def annotate(self, image, analysis_size, tracks):
        import numpy as np
        import torch
        from .rear_model import crop_car, inputs

        height, width = image.shape[:2]
        records, crops, selected = [], [], []
        for track, box in zip(*native_boxes(image, analysis_size, tracks), strict=True):
            if track['identity'][1] != 2:
                continue
            record = {'identity': track['identity'], 'native_box': list(box)}
            records.append(record)
            reason = ineligible(box, width, height)
            if reason:
                record['reason'] = reason
            else:
                selected.append(record)
                crops.append(crop_car(image, box))
        if crops:
            with torch.inference_mode():
                scores, points = self.model(inputs(np.stack(crops), self.model.grid.device))
            for record, score, pair in zip(selected, scores.tolist(), points.tolist(), strict=True):
                record.update(score=score, **suggestion(score, pair))
        return records

"""Experimental car rear score and two image-space keypoints. No signal state."""
import hashlib

import numpy as np
import torch
from torch import nn

from cheating_racer_detect.paths import local_path

SHAPE = (64, 96, 3)
HEADER = b'CRD-rear-v1\n'


def crop_car(image, box):
    import cv2

    x, y, right, bottom = box
    return cv2.resize(image[y:bottom, x:right], (SHAPE[1], SHAPE[0]), interpolation=cv2.INTER_AREA)


def inputs(crops, device):
    return torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255


def _block(source, target, stride=1):
    return nn.Sequential(nn.Conv2d(source, target, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(target), nn.SiLU())


def _channels(images):
    blue, green, red = images.unbind(1)
    return torch.cat((images*2-1, (red-.5*(green+blue)).unsqueeze(1)*4), dim=1)


class RearModel(nn.Module):
    """Disjoint supervision. One shared left-lamp filter also sees reflected right lamps."""

    def __init__(self):
        super().__init__()
        self.pose = nn.Sequential(
            _block(4, 16, 2), _block(16, 24, 2), _block(24, 32),
            _block(32, 48, 2), _block(48, 64, 2),
            nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(.25), nn.Linear(64*2*3, 1))
        self.features = nn.Sequential(_block(4, 16, 2), _block(16, 24), _block(24, 32, 2))
        self.locator = nn.Sequential(_block(34, 32), _block(32, 32), _block(32, 24),
                                     nn.Conv2d(24, 1, 1))
        y, x = torch.meshgrid((torch.arange(16)+.5)/16, (torch.arange(24)+.5)/24, indexing='ij')
        self.register_buffer('grid', torch.stack((x, y)), persistent=False)

    def heatmaps(self, images):
        features = self.features(_channels(images))
        coords = self.grid.expand(len(images), -1, -1, -1)*2-1
        return self.locator(torch.cat((features, coords), dim=1)).flatten(1)

    def pose_logits(self, images):
        blue, green, red = images.unbind(1)
        luma = .299*red+.587*green+.114*blue
        contrast = (luma-luma.mean((1, 2), keepdim=True))/(luma.std((1, 2), keepdim=True)+.04)
        redness = ((red-green)/(red+green+.1)).clamp(-.35, .35)
        color = redness-redness.mean((1, 2), keepdim=True)
        return self.pose(torch.stack((contrast, color*6, (blue-green)*5, luma*2-1), dim=1)).flatten()

    def forward(self, images):
        both = torch.cat((images, images.flip(3)))
        direct, mirrored = self.pose_logits(both).chunk(2)
        score = ((direct+mirrored)/2).sigmoid()
        maps = self.heatmaps(both)
        if not (torch.isfinite(maps).all() & torch.isfinite(direct).all() & torch.isfinite(mirrored).all()):
            raise ValueError('non-finite predictions')
        peaks = maps.argmax(1)
        points = self.grid.flatten(1).T[peaks]
        left, right = points.chunk(2)
        right = torch.stack((1-right[:, 0], right[:, 1]), dim=1)
        return score, torch.stack((left, right), dim=1)


# Fixed-size, float-only inference state. No archive metadata or executable object loader.
def _tensors(model):
    return [v for v in model.state_dict().values() if v.is_floating_point()]


def encode(model):
    arrays = [t.cpu().numpy().astype('<f4', copy=False) for t in _tensors(model)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('non-finite weights')
    return HEADER + b''.join(a.tobytes() for a in arrays)


def load_model(path, digest, device='cpu'):
    model = RearModel()
    size = len(HEADER)+4*sum(t.numel() for t in _tensors(model))
    with local_path(path).open('rb') as stream:
        raw = stream.read(size+1)
    if len(raw) != size or not raw.startswith(HEADER) or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('rear model identity mismatch')
    values = np.frombuffer(raw, dtype='<f4', offset=len(HEADER)).copy()
    if not np.isfinite(values).all():
        raise ValueError('non-finite weights')
    offset = 0
    for tensor in _tensors(model):
        end = offset+tensor.numel()
        tensor.copy_(torch.from_numpy(values[offset:end]).view_as(tensor))
        offset = end
    if any((v < 0).any() for k, v in model.state_dict().items() if k.endswith('running_var')):
        raise ValueError('invalid batch normalization variance')
    return model.to(device).eval()

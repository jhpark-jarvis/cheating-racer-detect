"""Train and evaluate the optional rear-view model on trusted local crop archives."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from cheating_racer_detect.paths import local_path
from .rear_model import RearModel, SHAPE, encode, inputs, load_model


def dataset(path):
    """One row per observed car. Missing pairs are excluded from keypoint supervision."""
    with np.load(local_path(path), allow_pickle=False) as data:
        crops, rear, points, groups = (data[key] for key in ('bgr', 'rear', 'points', 'group'))
    n = len(crops)
    if (n == 0 or crops.shape != (n, *SHAPE) or crops.dtype != np.uint8
            or rear.shape != (n,) or rear.dtype != np.uint8 or not (rear <= 1).all()
            or groups.shape != (n,) or groups.dtype.kind != 'U' or (np.char.strip(groups) == '').any()
            or points.shape != (n, 2, 2) or points.dtype != np.float32):
        raise ValueError('invalid crop dataset')
    present = (points != -1).any(axis=(1, 2))
    labels = points[present]
    if (not rear[present].all() or not ((labels >= 0) & (labels <= 1)).all()
            or not (labels[:, 0, 0] < labels[:, 1, 0]).all()):
        raise ValueError('invalid lamp pair')
    return crops, rear, points, set(np.char.strip(groups).tolist())


def supervision(data):
    _, rear, points, _ = data
    marked = points[:, 0, 0] >= 0
    if not marked.any() or rear.min() == rear.max():
        raise ValueError('need both orientations and at least one annotated pair')
    return marked, np.median(points[marked], axis=0)


def _augment(images):
    random = torch.rand(len(images), 3, 1, 1, device=images.device)
    gamma = images.pow(.55+random[:, :1])
    return (gamma*(.6+.8*random[:, 1:2])+.14*(random[:, 2:]-.5)).clamp(0, 1)


def _jitter(images, target=None):
    # Map output coordinates to input pixel centers. Use the inverse for supervision.
    n = len(images)
    scale = .87+.26*torch.rand(n, 2, device=images.device)
    shift = .18*(torch.rand_like(scale)-.5)
    if target is not None:
        # Keep even the outermost lamp inside the crop after the transform.
        mapped = (target*2-1-shift)/scale
        shift = shift + scale*(mapped-mapped.clamp(-.96, .96))
        target = (mapped.clamp(-.96, .96)+1)/2
    transform = torch.cat((torch.diag_embed(scale), shift.unsqueeze(2)), dim=2)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode='border', align_corners=False), target


def lamp_batch(images, points, flip):
    """Convert either side to a left lamp task by reflecting pixels AND landmarks."""
    reflected = torch.stack((1-points[:, 1, 0], points[:, 1, 1]), dim=1)
    return (torch.where(flip[:, None, None, None], images.flip(3), images),
            torch.where(flip[:, None], reflected, points[:, 0]))


def fit(data, device, steps=600):
    marked, _ = supervision(data)
    crops, rear, points, _ = data
    images = inputs(crops, device)
    labels = torch.from_numpy(rear).to(device).float()
    keys = torch.from_numpy(points[marked]).to(device)
    annotated = images[torch.from_numpy(marked).to(device)]
    model = RearModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        index = torch.randint(len(images), (64,), device=device)
        batch, _ = _jitter(_augment(images[index]))
        flip = torch.rand(64, 1, 1, 1, device=device) < .5
        logits = model.pose_logits(torch.where(flip, batch.flip(3), batch))
        angle_loss = F.binary_cross_entropy_with_logits(logits, labels[index])

        index = torch.randint(len(keys), (32,), device=device)
        sample, target = lamp_batch(annotated[index], keys[index], torch.rand(32, device=device) < .5)
        sample, target = _jitter(sample, target)
        delta = model.grid-target[:, :, None, None]
        weights = (-delta.square().sum(1)/(.05**2*2)).flatten(1).softmax(1)
        lamp_loss = F.cross_entropy(model.heatmaps(_augment(sample)), weights)
        optimizer.zero_grad(set_to_none=True)
        (angle_loss+lamp_loss).backward()
        optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model, crops):
    device = model.grid.device
    batches = [model(inputs(crops[i:i+64], device)) for i in range(0, len(crops), 64)]
    return tuple(torch.cat(tensors).cpu().numpy() for tensors in zip(*batches))


def report(data, scores, points, anchor):
    _, rear, reference, _ = data
    marked = reference[:, 0, 0] >= 0
    selected = scores >= .5
    positive = rear == 1
    result = {key: int(mask.sum()) for key, mask in (
        ('tp', selected & positive), ('fp', selected & ~positive),
        ('fn', ~selected & positive), ('tn', ~selected & ~positive), ('pairs', marked))}
    for name, prediction in [('median', anchor), ('model', points)]:
        error = np.linalg.norm(prediction-reference, axis=2).max(axis=1)
        correct = (error <= .10) & marked
        result[name+'_hits'] = int(correct.sum())
        result[name+'_error_p50'] = float(np.median(error[marked])) if marked.any() else None
        if name == 'model':
            result['joint_hits'] = int((selected & correct).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train')
    parser.add_argument('evaluation')
    parser.add_argument('weights')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--evaluate-sha256', help='reuse a local checkpoint and skip training')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    train, evaluation = dataset(args.train), dataset(args.evaluation)
    if train[3] & evaluation[3]:
        parser.error('source groups overlap')
    _, anchor = supervision(train)
    args.weights = local_path(args.weights)
    if args.evaluate_sha256 is None:
        if args.weights.exists():
            parser.error('weights already exist')
        raw = encode(fit(train, args.device))
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory(dir=args.weights.parent) as directory:
            tmp = Path(directory)/'rear.bin'
            tmp.write_bytes(raw)
            # Publish without overwriting another run, even on concurrent creation.
            args.weights.hardlink_to(tmp)
    else:
        digest = args.evaluate_sha256
    model = load_model(args.weights, digest, args.device)
    scores, points = predict(model, evaluation[0])
    print(json.dumps(dict(sha256=digest, **report(evaluation, scores, points, anchor)), allow_nan=False))


if __name__ == '__main__':
    main()

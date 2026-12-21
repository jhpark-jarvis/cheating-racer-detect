"""Optional local adapters for the road review experiment. No model downloads.

UFLDv2 inference adapter adapted from cfzd/Ultra-Fast-Lane-Detection-v2
c903880678454dfd9b55a63022368db05c00bc6d (model_culane.py, backbone.py).
Fixed CULane ResNet-18, inference only, no pretrained initialization or TTA.
The following notice applies to that adaptation, not to weights or datasets.

MIT License

Copyright (c) 2022 zequn qin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import gc
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cheating_racer_detect.analysis import (
    DetectorBatch, Letterbox, UFLDOutput, decode_ufld, post_nms_observations,
)
from cheating_racer_detect.errors import AppError
from cheating_racer_detect.paths import local_path

REVISION = '6ddff4824372906469a7fae2dc3206c7aa4bbaee'
DETECTOR = 'f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30'
LANES = '956616371ee758551c455d28c1c8a9732b39d7fbd85bc70b9869424a5121f967'
HEADS = {'loc_row': (200, 72), 'loc_col': (100, 81), 'exist_row': (2, 72), 'exist_col': (2, 81)}


def load_weights(model, path, size, digest):
    import torch

    with local_path(path).open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != size or hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise AppError('MODEL_DIGEST', '지정된 모델 파일의 크기와 SHA-256을 확인하세요.')
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
        stream.seek(0)
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise AppError('MODEL_DIGEST', '로드 중 모델이 변경되었습니다.')
    state = state.get('model', state)
    if all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    required = model.state_dict()
    if (state.keys() != required.keys() or any(
            type(value) is not torch.Tensor or value.dtype != required[key].dtype
            or value.shape != required[key].shape
            or any(not torch.isfinite(chunk).all() for chunk in value.view(-1).split(1048576))
            for key, value in state.items())):
        raise AppError('MODEL_STATE', '모델 구조와 가중치가 일치하지 않습니다.')
    model.load_state_dict(state, strict=True, assign=True)


def yolox_source(folder):
    # Only operator-provisioned, trusted code. Never supplied by an upload.
    folder = local_path(folder)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(folder), *args],
                                       stderr=subprocess.DEVNULL, text=True, timeout=20).strip()
    if (git('rev-parse', 'HEAD') != REVISION or git('status', '--porcelain', '--untracked-files=all')
            or Path(git('rev-parse', '--show-toplevel')) != folder):
        raise AppError('MODEL_SOURCE', '고정된 YOLOX Git 소스와 변경 상태를 확인하세요.')
    sys.path.insert(0, str(folder))
    try:
        import yolox
        if Path(yolox.__file__).resolve() != folder/'yolox/__init__.py':
            raise AppError('MODEL_SOURCE', 'YOLOX 로드 경로가 다릅니다.')
        from yolox.exp import get_exp
        from yolox.utils import postprocess
        return get_exp(exp_name='yolox-s').get_model(), postprocess
    finally:
        sys.path.remove(str(folder))


def lane_network():
    from torch import nn
    from torchvision.models import resnet18
    from collections import OrderedDict

    net = nn.Module()
    blocks = list(resnet18(weights=None).named_children())[:-2]
    net.model = nn.Sequential(OrderedDict(blocks))
    net.pool = nn.Conv2d(512, 8, 1)
    net.cls = nn.Sequential(nn.LayerNorm(4000), nn.Linear(4000, 2048),
                            nn.ReLU(), nn.Linear(2048, 91224))
    return net


def file_backed_projection(layer):
    """Keep the large read-only CPU projection out of the Windows commit charge.

    This is an anonymous job-owned temporary copy. NumPy retains its mapping for
    the tensor's lifetime. No reusable checkpoint, lossy dtype or model update.
    """
    import numpy as np
    import torch

    with tempfile.TemporaryFile(dir=local_path(tempfile.gettempdir())) as stream:
        matrix = np.memmap(stream, dtype=np.float32, mode='w+', shape=tuple(layer.weight.shape))
        np.copyto(matrix, layer.weight.detach().numpy(), casting='no')
        matrix.flush()
        layer.weight = torch.nn.Parameter(torch.from_numpy(matrix), requires_grad=False)


class RoadModels:
    model_id = 'yolox-s:' + DETECTOR
    lane_id = 'ufld-r18:' + LANES

    def __init__(self, root, device, *, tracks_only=False):
        import torch
        import cv2

        if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
            raise AppError('DEVICE_UNAVAILABLE', '선택한 장치를 사용할 수 없습니다.')
        root = local_path(root)
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        self.device = device
        with torch.device('cpu'):
            detector, self.postprocess = yolox_source(root/'models/yolox')
            load_weights(detector, root/'models/weights/yolox_s.pth', 72089125, DETECTOR)
            if tracks_only:
                self.lane_id = None
            else:
                with torch.device('meta'):
                    lanes = lane_network()
                load_weights(lanes, root/'ufld-checkpoints/culane_res18.pth', 825264756, LANES)
                if device == 'cpu':
                    file_backed_projection(lanes.cls[3])
        # Release legacy loader reference cycles before FFmpeg and inference.
        gc.collect()
        self.detector = detector.eval().to(device)
        self.lanes = None if tracks_only else lanes.eval().to(device)

    def detect(self, frame, image):
        import torch
        import numpy as np
        import cv2

        geom = Letterbox(frame.width, frame.height)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        w, h = geom.resized_width, geom.resized_height
        canvas[:h, :w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        data = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
        with torch.inference_mode():
            tensor = torch.from_numpy(data).unsqueeze(0).to(self.device)
            raw = self.detector(tensor)
            if raw.shape != (1, 8400, 85) or raw.dtype != torch.float32 or not torch.isfinite(raw).all():
                raise ValueError('invalid detector output')
            result = self.postprocess(raw, 80, conf_thre=.10, nms_thre=.45)[0]
            rows = [] if result is None else result.cpu().tolist()
        return DetectorBatch(frame, post_nms_observations(rows, geom, self.model_id), geom, self.model_id)

    def boundaries(self, frame, pixels):
        import torch
        from PIL import Image
        from torchvision.transforms import functional as tf

        rgb = Image.frombytes('RGB', (frame.width, frame.height), pixels, 'raw', 'BGR')
        with torch.inference_mode():
            x = tf.to_tensor(tf.resize(rgb, [533, 1600]))
            x = tf.normalize(x, [.485, .456, .406], [.229, .224, .225])
            features = self.lanes.model(x[:, -320:, :].unsqueeze(0).contiguous().to(self.device))
            raw = self.lanes.cls(self.lanes.pool(features).flatten(1))
            if raw.shape != (1, 91224) or raw.dtype != torch.float32 or not torch.isfinite(raw).all():
                raise ValueError('invalid lane output')
            heads = raw.cpu().split([a*b*4 for a, b in HEADS.values()], dim=1)
            logits = {key: part.reshape(1, *HEADS[key], 4).numpy() for key, part in zip(HEADS, heads)}
        return decode_ufld(frame, UFLDOutput(frame, self.lane_id, 0, logits))

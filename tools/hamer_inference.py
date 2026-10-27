"""CUDA-only numeric HaMeR for the isolated live trial (Python 3.9 compatible)."""
import contextlib
import io
import importlib
import inspect
import textwrap
from types import MethodType
import time

import cv2
import numpy as np
import torch

from hamer_model_loader import load_model


def enable_sdpa(backbone):
    """Same trained QKV/projection, Torch fused inference attention kernels."""
    def forward(module, x):
        batch,length,_ = x.shape
        qkv = module.qkv(x).reshape(batch,length,3,module.num_heads,-1).permute(2,0,3,1,4)
        q,k,v = qkv.unbind(0)
        attended = torch.nn.functional.scaled_dot_product_attention(q,k,v,dropout_p=0.,scale=module.scale)
        return module.proj_drop(module.proj(attended.transpose(1,2).reshape(batch,length,-1)))
    count = 0
    for module in backbone.modules():
        if module.__class__.__name__ == 'Attention':
            module.forward = MethodType(forward,module)
            count += 1
    if count != 32:
        raise ValueError('Unexpected HaMeR backbone attention layout')


def capture_safe_constants(model):
    """Keep identical constants on GPU and avoid reading fixed topology from GPU.

    Author head builds a CPU zero then synchronously copies it. SMPL-X reads
    each constant parent index back from CUDA to index a Python list. Neither
    operation is graph-capturable. Only constant placement and indexing are
    changed, with exact source guards and unchanged trained computation.
    """
    head = model.mano_head
    source = textwrap.dedent(inspect.getsource(type(head).forward))
    old = 'torch.zeros(batch_size, 1, 1).to(x.device)'
    if source.count(old) != 1:
        raise ValueError('Unexpected HaMeR zero token construction')
    namespace = dict(importlib.import_module(type(head).__module__).__dict__)
    if source.count('pred_hand_pose[:, [0]]') != 1:
        raise ValueError('Unexpected HaMeR root orientation indexing')
    source = source.replace('pred_hand_pose[:, [0]]','pred_hand_pose[:, 0:1]')
    exec(compile(source.replace(old,'torch.zeros(batch_size, 1, 1, device=x.device)'),
                 '<hamer GPU zero token>','exec'),namespace)
    head.forward = MethodType(namespace['forward'],head)
    lbs = importlib.import_module('smplx.lbs')
    source = textwrap.dedent(inspect.getsource(lbs.batch_rigid_transform))
    old = 'transform_chain[parents[i]]'
    if source.count(old) != 1:
        raise ValueError('Unexpected SMPL-X parent indexing')
    namespace = dict(lbs.__dict__)
    namespace['_hamer_parent_indices'] = tuple(model.mano.parents.detach().cpu().tolist())
    exec(compile(source.replace(old,'transform_chain[_hamer_parent_indices[i]]'),
                 '<MANO constant parent indices>','exec'),namespace)
    lbs.batch_rigid_transform = namespace['batch_rigid_transform']


class HalfBackbone(torch.nn.Module):
    """Resident FP16 ViT; the trained pose decoder and MANO stay in FP32."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.half()

    def forward(self, image):
        return self.backbone(image.half()).float()


class HamerInference:
    def __init__(self, config, progress=None):
        if not torch.cuda.is_available():
            raise RuntimeError('HaMeR trial requires an NVIDIA CUDA GPU')
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, self.cfg, self.dataset = load_model(
            'hamer', config['vendor'], config['weights'], config['model_config'],
            config['mano'], config['mean'],
            skip_random_init=config.get('fast_init',False),progress=progress)
        if progress:progress('cuda')
        self.model = self.model.cuda().eval()
        self._graph = self._graph_input = self._graph_output = None
        self.preprocessing = config.get('preprocessing', 'author')
        self.utils = importlib.import_module('hamer.datasets.utils')
        self.precision = config.get('precision', 'fp32')
        if self.precision == 'backbone_fp16':
            self.model.backbone = HalfBackbone(self.model.backbone)
        elif self.precision != 'fp32':
            raise ValueError('Unknown HaMeR precision: '+self.precision)
        if config.get('sdpa',False):
            enable_sdpa(self.model.backbone)
        if progress:progress('warmup')
        with torch.inference_mode():
            dummy = torch.zeros((1, 3, 256, 256), device='cuda')
            for _ in range(5):
                self.model(dict(img=dummy))
            torch.cuda.synchronize()
        if config.get('cuda_graph',False):
            if progress:progress('graph')
            self.capture_graph()

    def capture_graph(self):
        """Replay the unchanged fixed-shape inference graph with less CPU launch work."""
        capture_safe_constants(self.model)
        with torch.inference_mode():
            self._graph_input = torch.zeros((1,3,256,256),device='cuda')
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(dict(img=self._graph_input))
            current.wait_stream(stream)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_output = self.model(dict(img=self._graph_input))
            self._graph.replay()
            torch.cuda.synchronize()

    def infer(self, image, box, right=True):
        """Author crop, handedness flip and projection; no detector or smoothing."""
        start = time.perf_counter()
        dataset = self.dataset(self.cfg, image,
                               np.asarray(box, np.float32).reshape(1, 4),
                               np.asarray([right]), rescale_factor=1.0)
        if self.preprocessing == 'opencv':
            sample = self.prepare_opencv(dataset, image, right)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                sample = dataset[0]
        tensor = torch.from_numpy(np.ascontiguousarray(sample['img'])).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        prepared = time.perf_counter()
        with torch.inference_mode():
            if self._graph is None:
                output = self.model(dict(img=tensor))
            else:
                self._graph_input.copy_(tensor)
                self._graph.replay()
                output = self._graph_output
        torch.cuda.synchronize()
        inferred = time.perf_counter()
        uv = output['pred_keypoints_2d'][0].float().cpu().numpy()
        if uv.shape != (21, 2) or not np.isfinite(uv).all():
            raise ValueError('HaMeR returned invalid joints')
        uv[:, 0] *= 1 if right else -1
        xy = uv * float(sample['box_size']) + sample['box_center']
        return dict(xy=xy.tolist(), precision=self.precision,
                    cuda_graph=self._graph is not None,
                    preparation_ms=1000*(prepared-start),
                    inference_ms=1000*(inferred-prepared),
                    total_ms=1000*(time.perf_counter()-start))

    def prepare_opencv(self, dataset, image, right):
        """Same Gaussian sigma/truncation/nearest edges and author affine crop.

        OpenCV filters float32 instead of skimage's full-image float64. Its
        effect on final joints is measured against the original 115 images.
        """
        center = dataset.center[0].copy()
        side = self.utils.expand_to_aspect_ratio(
            dataset.scale[0]*200, target_aspect_ratio=self.cfg.MODEL.BBOX_SHAPE).max()
        factor = float(side)/dataset.img_size/2
        prepared = image
        if factor > 1.1:
            sigma = (factor-1)/2
            radius = int(4*sigma+.5)
            prepared = cv2.GaussianBlur(image.astype(np.float32),
                                        (2*radius+1,2*radius+1),sigma,
                                        borderType=cv2.BORDER_REPLICATE)
        patch, _ = self.utils.generate_image_patch_cv2(
            prepared,center[0],center[1],side,side,dataset.img_size,dataset.img_size,
            not right,1.,0.,border_mode=cv2.BORDER_CONSTANT)
        tensor = patch[:,:,::-1].transpose(2,0,1).astype(np.float32)
        for channel in range(3):
            tensor[channel] = (tensor[channel]-dataset.mean[channel])/dataset.std[channel]
        return dict(img=tensor,box_center=center,box_size=side)

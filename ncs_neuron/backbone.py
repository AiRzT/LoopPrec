"""Inference adapter for the frozen frequency-domain RealisticLoopedMPM3D.

Construct once after loading the FP32 checkpoint on its final device. Pass the
adapter to scale.coarse_map, which owns normalization, masks and transfers.
Re-encode the gates for each new material or forcing direction. The input
model is never modified, so the reference path can run alongside this one.
"""
import torch
from torch import nn
from torch.nn import functional as F


_NAMES = ("e1", "e2", "bot1", "bot2", "d2", "d1")
_LAYOUT = torch.channels_last_3d


class _Backbone:
    def __init__(self, model, mode):
        self.model = model
        self.mode = mode
        self.device_type = model.head.weight.device.type
        self.jacobi_skip = model.jacobi_skip
        self.blocks = tuple(getattr(model, name) for name in _NAMES)
        self.weights = {}
        if mode != "cache":
            # Prepare recurrent convolution filters outside the captured step.
            # Keep gates, pooling, resize, additions and output in FP32. Static
            # material encoding is also FP32, even in the mixed variant.
            dtype = torch.bfloat16 if mode == "mixed" else torch.float32
            for layer in (*self.blocks,model.head):
                for conv in layer.modules():
                    if isinstance(conv,nn.Conv3d):
                        if conv.bias is not None or conv.padding_mode != "zeros":
                            raise ValueError("Expected a zero-bias, zero-padded residual branch")
                        self.weights[conv] = conv.weight.detach().to(
                            dtype=dtype,memory_format=_LAYOUT)

    @torch.inference_mode()
    def encode_material(self, static_feats):
        with torch.autocast(self.device_type,enabled=False):
            raw = self.model.encode_material(static_feats.float())
            # Match the original order and arithmetic, including the addition
            # before multiplication. The cache belongs to this case alone.
            def gate(x):
                value = 1.0 + torch.tanh(x)
                return value if self.mode == "cache" else value.contiguous(memory_format=_LAYOUT)
            return tuple((gate(g1),gate(g2)) for g1,g2 in raw)

    def _conv(self, layer, x):
        if self.mode == "cache" or isinstance(layer,nn.Identity):
            return layer(x)
        weight = self.weights[layer]
        # BF16 weights are already packed. Only the convolution is autocast.
        # Explicit FP32 conversion keeps every non-convolution operation in
        # the original precision, including both residual skip additions.
        x = x.contiguous(memory_format=_LAYOUT)
        if self.mode == "mixed":
            with torch.autocast(self.device_type,dtype=torch.bfloat16,cache_enabled=False):
                y = F.conv3d(x,weight,None,layer.stride,layer.padding,layer.dilation,layer.groups)
            return y.float()
        return F.conv3d(x,weight,None,layer.stride,layer.padding,layer.dilation,layer.groups)

    def _block(self, index, x, gates):
        layer = self.blocks[index]
        g1,g2 = gates[index]
        h = self._conv(layer.conv1,x) * g1
        h = self._conv(layer.conv2,h) * g2
        return 0.5 * h + self._conv(layer.skip,x)

    @torch.inference_mode()
    def apply_vcycle(self, r8, gates):
        with torch.autocast(self.device_type,enabled=False):
            r8 = r8.float()
            if self.mode != "cache":
                r8 = r8.contiguous(memory_format=_LAYOUT)
            z1 = self._block(0,r8,gates)
            z2 = self._block(1,F.avg_pool3d(z1,2),gates)
            zb = self._block(2,F.avg_pool3d(z2,2),gates)
            zb = self._block(3,zb,gates)
            up2 = F.interpolate(zb,size=z2.shape[-3:],mode="trilinear",align_corners=False)
            u2 = self._block(4,torch.cat((up2,z2),dim=1),gates)
            up1 = F.interpolate(u2,size=z1.shape[-3:],mode="trilinear",align_corners=False)
            u1 = self._block(5,torch.cat((up1,z1),dim=1),gates)
            return self.jacobi_skip * r8 + self._conv(self.model.head,u1)


@torch.inference_mode()
def optimized(model, mode="cache"):
    """Cache exact FP32 gates, optionally use NDHWC FP32 or BF16 convolutions.

    'cache' preserves the original FP32 operation order and layout. 'fast'
    changes the recurrent memory layout and may change accumulation order.
    'mixed' additionally uses BF16 autocast only on recurrent convolutions.
    """
    if mode not in ("cache","fast","mixed"):
        raise ValueError(f"Unknown backbone mode {mode!r}")
    if model.head.weight.dtype != torch.float32:
        raise TypeError("Expected the original FP32 frequency checkpoint")
    return _Backbone(model,mode)

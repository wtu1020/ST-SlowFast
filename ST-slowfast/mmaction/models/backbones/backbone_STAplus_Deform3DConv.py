import warnings
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.logging import MMLogger, print_log
from mmengine.model import BaseModule
from mmengine.model.weight_init import kaiming_init
from mmengine.runner.checkpoint import _load_checkpoint, load_checkpoint

from mmaction.registry import MODELS
from .resnet3d import ResNet3d


class DeformConv3dFunction(torch.autograd.Function):
    """Deformable 3D Convolution - Autograd Function"""
    @staticmethod
    def forward(ctx, x, offset, weight, bias, stride, padding, dilation, groups):
        B, C, D, H, W = x.shape
        kernel_size = weight.shape[2:]
        ctx.save_for_backward(x, offset, weight, bias)
        ctx.stride, ctx.padding, ctx.dilation, ctx.groups = stride, padding, dilation, groups

        dtype = x.dtype
        device = x.device

        # Reshape offset
        offset = offset.reshape(B, 3, kernel_size[0], kernel_size[1], kernel_size[2], D, H, W)
        offset_d, offset_h, offset_w = offset[:, 0], offset[:, 1], offset[:, 2]

        # Coordinate calculation
        d_range = torch.arange(kernel_size[0], dtype=dtype, device=device).view(1, kernel_size[0], 1, 1, 1)
        h_range = torch.arange(kernel_size[1], dtype=dtype, device=device).view(1, 1, kernel_size[1], 1, 1)
        w_range = torch.arange(kernel_size[2], dtype=dtype, device=device).view(1, 1, 1, kernel_size[2], 1)

        d_coord = d_range + offset_d
        h_coord = h_range + offset_h
        w_coord = w_range + offset_w

        # Sample the input tensor with offset
        x_offset = nn.functional.grid_sample(x, torch.stack([w_coord, h_coord, d_coord], dim=-1), align_corners=True)

        # Convolution with offset
        output = nn.functional.conv3d(x_offset, weight, bias, stride, padding, dilation, groups)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, offset, weight, bias = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.stride, ctx.padding, ctx.dilation, ctx.groups
        grad_x = grad_offset = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_x = nn.functional.conv3d(grad_output, weight, bias, stride, padding, dilation, groups)
        if ctx.needs_input_grad[1]:
            grad_offset = torch.zeros_like(offset)
        if ctx.needs_input_grad[2]:
            grad_weight = nn.functional.conv3d(x, grad_output, bias, stride, padding, dilation, groups)
        if ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(dim=[0, 2, 3, 4])

        return grad_x, grad_offset, grad_weight, grad_bias, None, None, None, None


class DeformConv3d(nn.Module):
    """Deformable 3D Convolution Layer"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        self.offset_conv = nn.Conv3d(in_channels, 3 * kernel_size * kernel_size * kernel_size,
                                     kernel_size=kernel_size, stride=stride, padding=padding, bias=True)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, groups=groups, bias=False)

    def forward(self, x):
        offset = self.offset_conv(x)
        return DeformConv3dFunction.apply(x, offset, self.conv.weight, self.conv.bias,
                                          self.stride, self.padding, self.dilation, self.groups)


class DeformableAttentionModule(BaseModule):
    """Deformable 3D Convolution for Attention"""
    def __init__(self, in_channels: int = 2304, reduction_ratio: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio

        reduced_channels = in_channels // reduction_ratio
        if in_channels % reduction_ratio != 0:
            reduced_channels = max(1, in_channels // 8)

        # Deformable Channel Attention
        self.offset_conv1 = nn.Conv3d(in_channels, 3 * 3 * 3 * reduced_channels, kernel_size=3, padding=1)
        self.deform_conv1 = DeformConv3d(in_channels, reduced_channels, kernel_size=3, padding=1)

        self.offset_conv2 = nn.Conv3d(reduced_channels, 3 * 3 * 3 * in_channels, kernel_size=3, padding=1)
        self.deform_conv2 = DeformConv3d(reduced_channels, in_channels, kernel_size=3, padding=1)

        # Deformable Spatial Attention
        self.offset_conv_spatial = nn.Conv3d(in_channels, 3 * 3 * 3, kernel_size=3, padding=1)
        self.deform_conv_spatial = DeformConv3d(in_channels, 1, kernel_size=3, padding=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with deformable attention"""
        # Channel Attention
        offsets1 = self.offset_conv1(x)
        channel_attention = self.deform_conv1(x, offsets1)
        offsets2 = self.offset_conv2(channel_attention)
        channel_attention = self.deform_conv2(channel_attention, offsets2)
        channel_attention = self.sigmoid(channel_attention)

        # Spatial Attention
        offsets_spatial = self.offset_conv_spatial(x)
        spatial_attention = self.deform_conv_spatial(x, offsets_spatial)
        spatial_attention = self.sigmoid(spatial_attention)

        # Apply attention
        x = x * channel_attention * spatial_attention
        return x


class DeConvModule(BaseModule):
    """Deconvolution Module that includes deconv, normalization, and activation layers"""
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: Union[int, Tuple[int]] = (1, 1, 1),
                 padding: Union[int, Tuple[int]] = 0,
                 bias: bool = False,
                 with_bn: bool = True,
                 with_relu: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.with_bn = with_bn
        self.with_relu = with_relu

        self.conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Defines the computation performed at every call."""
        assert len(x.shape) == 5
        N, C, T, H, W = x.shape
        out_shape = (N, self.out_channels, self.stride[0] * T,
                     self.stride[1] * H, self.stride[2] * W)
        x = self.conv(x, output_size=out_shape)
        if self.with_bn:
            x = self.bn(x)
        if self.with_relu:
            x = self.relu(x)
        return x


class ResNet3dPathway(ResNet3d):
    """A pathway of Slowfast based on ResNet3d."""
    def __init__(self,
                 lateral: bool = False,
                 lateral_inv: bool = False,
                 lateral_norm: bool = False,
                 speed_ratio: int = 8,
                 channel_ratio: int = 8,
                 fusion_kernel: int = 5,
                 lateral_infl: int = 2,
                 lateral_activate: List[int] = [1, 1, 1, 1],
                 **kwargs) -> None:
        self.lateral = lateral
        self.lateral_inv = lateral_inv
        self.lateral_norm = lateral_norm
        self.speed_ratio = speed_ratio
        self.channel_ratio = channel_ratio
        self.fusion_kernel = fusion_kernel
        self.lateral_infl = lateral_infl
        self.lateral_activate = lateral_activate
        self._calculate_lateral_inplanes(kwargs)

        super().__init__(**kwargs)
        self.inplanes = self.base_channels
        if self.lateral and self.lateral_activate[0] == 1:
            if self.lateral_inv:
                self.conv1_lateral = DeConvModule(
                    self.inplanes * self.channel_ratio,
                    self.inplanes * self.channel_ratio // lateral_infl,
                    kernel_size=(fusion_kernel, 1, 1),
                    stride=(self.speed_ratio, 1, 1),
                    padding=((fusion_kernel - 1) // 2, 0, 0),
                    with_bn=True,
                    with_relu=True)
            else:
                self.conv1_lateral = ConvModule(
                    self.inplanes // self.channel_ratio,
                    self.inplanes * lateral_infl // self.channel_ratio,
                    kernel_size=(fusion_kernel, 1, 1),
                    stride=(self.speed_ratio, 1, 1),
                    padding=((fusion_kernel - 1) // 2, 0, 0),
                    bias=False,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg if self.lateral_norm else None,
                    act_cfg=self.act_cfg if self.lateral_norm else None)

        self.lateral_connections = []
        for i in range(len(self.stage_blocks)):
            planes = self.base_channels * 2**i
            self.inplanes = planes * self.block.expansion

            if lateral and i != self.num_stages - 1 \
                    and self.lateral_activate[i + 1]:
                lateral_name = f'layer{(i + 1)}_lateral'
                if self.lateral_inv:
                    conv_module = DeConvModule(
                        self.inplanes * self.channel_ratio,
                        self.inplanes * self.channel_ratio // lateral_infl,
                        kernel_size=(fusion_kernel, 1, 1),
                        stride=(self.speed_ratio, 1, 1),
                        padding=((fusion_kernel - 1) // 2, 0, 0),
                        bias=False,
                        with_bn=True,
                        with_relu=True)
                else:
                    conv_module = ConvModule(
                        self.inplanes // self.channel_ratio,
                        self.inplanes * lateral_infl // self.channel_ratio,
                        kernel_size=(fusion_kernel, 1, 1),
                        stride=(self.speed_ratio, 1, 1),
                        padding=((fusion_kernel - 1) // 2, 0, 0),
                        bias=False,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg if self.lateral_norm else None,
                        act_cfg=self.act_cfg if self.lateral_norm else None)
                setattr(self, lateral_name, conv_module)
                self.lateral_connections.append(lateral_name)

    def _calculate_lateral_inplanes(self, kwargs):
        """Calculate inplanes for lateral connection."""
        depth = kwargs.get('depth', 50)
        expansion = 1 if depth < 50 else 4
        base_channels = kwargs.get('base_channels', 64)
        lateral_inplanes = []
        for i in range(kwargs.get('num_stages', 4)):
            if expansion % 2 == 0:
                planes = base_channels * (2 ** i) * ((expansion // 2) ** (i > 0))
            else:
                planes = base_channels * (2**i) // (2**(i > 0))
            if self.lateral and self.lateral_activate[i]:
                if self.lateral_inv:
                    lateral_inplane = planes * self.channel_ratio // self.lateral_infl
                else:
                    lateral_inplane = planes * self.lateral_infl // self.channel_ratio
            else:
                lateral_inplane = 0
            lateral_inplanes.append(lateral_inplane)
        self.lateral_inplanes = lateral_inplanes

    def init_weights(self, pretrained: Optional[str] = None) -> None:
        """Initiate the parameters from checkpoint or scratch."""
        if pretrained:
            self.pretrained = pretrained

        super().init_weights()
        for module_name in self.lateral_connections:
            layer = getattr(self, module_name)
            for m in layer.modules():
                if isinstance(m, (nn.Conv3d, nn.Conv2d)):
                    kaiming_init(m)


pathway_cfg = {
    'resnet3d': ResNet3dPathway,
}


def build_pathway(cfg: Dict, *args, **kwargs) -> nn.Module:
    """Build pathway."""
    if not (isinstance(cfg, dict) and 'type' in cfg):
        raise TypeError('cfg must be a dict containing the key "type"')
    cfg_ = cfg.copy()

    pathway_type = cfg_.pop('type')
    if pathway_type not in pathway_cfg:
        raise KeyError(f'Unrecognized pathway type {pathway_type}')

    pathway_cls = pathway_cfg[pathway_type]
    pathway = pathway_cls(*args, **kwargs, **cfg_)

    return pathway


@MODELS.register_module()
class ResNet3dSlowFast(BaseModule):
    """Slowfast backbone."""
    def __init__(self,
                 pretrained: Optional[str] = None,
                 resample_rate: int = 8,
                 speed_ratio: int = 8,
                 channel_ratio: int = 8,
                 slow_pathway: Dict = dict(
                     type='resnet3d',
                     depth=50,
                     pretrained=None,
                     lateral=True,
                     conv1_kernel=(1, 7, 7),
                     conv1_stride_t=1,
                     pool1_stride_t=1,
                     inflate=(0, 0, 1, 1)),
                 fast_pathway: Dict = dict(
                     type='resnet3d',
                     depth=50,
                     pretrained=None,
                     lateral=False,
                     base_channels=8,
                     conv1_kernel=(5, 7, 7),
                     conv1_stride_t=1,
                     pool1_stride_t=1),
                 init_cfg: Optional[Union[Dict, List[Dict]]] = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.pretrained = pretrained
        self.resample_rate = resample_rate
        self.speed_ratio = speed_ratio
        self.channel_ratio = channel_ratio

        if slow_pathway['lateral']:
            slow_pathway['speed_ratio'] = speed_ratio
            slow_pathway['channel_ratio'] = channel_ratio

        self.slow_path = build_pathway(slow_pathway)
        self.fast_path = build_pathway(fast_pathway)

    def init_weights(self, pretrained: Optional[str] = None) -> None:
        """Initiate weights."""
        if pretrained:
            self.pretrained = pretrained

        if isinstance(self.pretrained, str):
            logger = MMLogger.get_current_instance()
            msg = f'load model from: {self.pretrained}'
            print_log(msg, logger=logger)
            load_checkpoint(self, self.pretrained, strict=True, logger=logger)
        elif self.pretrained is None:
            self.fast_path.init_weights()
            self.slow_path.init_weights()
        else:
            raise TypeError('pretrained must be a str or None')

    def forward(self, x: torch.Tensor) -> tuple:
        """Forward pass."""
        x_slow = nn.functional.interpolate(
            x,
            mode='nearest',
            scale_factor=(1.0 / self.resample_rate, 1.0, 1.0))
        x_slow = self.slow_path.conv1(x_slow)
        x_slow = self.slow_path.maxpool(x_slow)

        x_fast = nn.functional.interpolate(
            x,
            mode='nearest',
            scale_factor=(1.0 / (self.resample_rate // self.speed_ratio), 1.0, 1.0))
        x_fast = self.fast_path.conv1(x_fast)
        x_fast = self.fast_path.maxpool(x_fast)

        if self.slow_path.lateral:
            x_fast_lateral = self.slow_path.conv1_lateral(x_fast)
            x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)

        for i, layer_name in enumerate(self.slow_path.res_layers):
            res_layer = getattr(self.slow_path, layer_name)
            x_slow = res_layer(x_slow)
            res_layer_fast = getattr(self.fast_path, layer_name)
            x_fast = res_layer_fast(x_fast)
            if (i != len(self.slow_path.res_layers) - 1
                    and self.slow_path.lateral):
                lateral_name = self.slow_path.lateral_connections[i]
                conv_lateral = getattr(self.slow_path, lateral_name)
                x_fast_lateral = conv_lateral(x_fast)
                x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)

        out = (x_slow, x_fast)

        return out
